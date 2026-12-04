# -*- coding: utf-8 -*-
"""
loader.py — потоковая подача данных в обучение (Э3 §2.2).

Принцип: НИКАКИХ полнокорпусных ДИСКОВЫХ тензорных кэшей — они не масштабируются на целевой
корпус (100–300 тыс. ионограмм). Декодирование сырья происходит НА ЛЕТУ в воркерах
torch DataLoader по описи data/manifest.csv (см. pyon.manifest); префетч воркеров
перекрывает шаг GPU. Требование Э3: суммарная скорость воркеров ≥ 2× скорости шага
обучения — мерить в dry-прогоне (throughput()).
IO-предел (замер 2026-09-05: корпус 33+ ГБ на диске QEMU не влезает в page cache; случайное
чтение 200–450 обр/с против 2600 обр/с у GPU) закрывается по Э3 §2.2 ОГРАНИЧЕННЫМ RAM-кэшем
декодированных образцов в `pyon.training` (`--cache_gb`; заполняется в нулевой эпохе через
воркеры, далее батчи из памяти; дисковых артефактов нет) и дискодружественным порядком
чтения `BlockShuffleSampler` для нулевой эпохи.

Датасеты (тензоры отдаются КОМПАКТНЫМИ — uint8/int8: через IPC воркер→главный процесс
идёт в 5 раз меньше байт, чем float32/int64; в тренировочном цикле на GPU:
`x = x.to(dev).float().div_(255)`, `y = y.to(dev).long()` — замер E0 2026-09-04, 4 CPU):
  VerticalDataset  — (RSF|SBF)+SAO → X uint8 [2,128,128] (амплитуда над медианой+6 дБ,
                     0..24 дБ → 0..255), Y int8 [128,128] (BG/F2/F1/E/Es из полилиний ARTIST),
                     P float32 [128] — профиль NHPC fp(h) на h_axis (NaN вне нижней стороны).
  ObliqueDataset   — SAO → синтетическая НЗ-маска int8 [128,128] (классы OB_CLASSES)
                     сферическим секансом; дальность D — случайная из d_set на каждый
                     показ (fixed_d — для валидации); component: "O" | "X".
                     «Сырьё» для НЗ порождает рендерер на GPU уже В батче — тут только маски.

Пример:
    df = pd.read_csv("data/manifest.csv")
    ds = VerticalDataset(df[df.split == "train"])
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True,
                                     num_workers=8, persistent_workers=True, prefetch_factor=4)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pyon import digi_formats as dfm                              # noqa: E402
from pyon import oblique_synth as obs                             # noqa: E402
from pyon import canon                                            # noqa: E402


class VerticalDataset(Dataset):
    """ВЗ: декодирование пары (сырьё, SAO) на лету в воркере DataLoader."""

    def __init__(self, manifest: pd.DataFrame):
        self.paths = manifest["path"].to_numpy()
        self.saos = manifest["sao"].to_numpy()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i: int):
        """→ (X uint8 [2,NH,NF], Y int8 [NH,NF], P float32 [NH] — fp(h) профиля NHPC, NaN вне валидности)."""
        try:
            x = np.ascontiguousarray(dfm.read_canon(str(ROOT / self.paths[i])), dtype=np.uint8)
            sao = dfm.read_sao(str(ROOT / self.saos[i]))
            y = np.ascontiguousarray(canon.masks_from_sao(sao), dtype=np.int8)
            p = canon.profile_from_sao(sao)
        except Exception:
            # битый файл не должен ронять эпоху: отдаём пустой образец (фон),
            # доля таких — метрика санити E0 (логировать в TensorBoard)
            x = np.zeros((2, canon.NH, canon.NF), np.uint8)
            y = np.zeros((canon.NH, canon.NF), np.int8)
            p = np.full(canon.NH, np.nan, np.float32)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(p)


class ObliqueDataset(Dataset):
    """НЗ-синтетика: только SAO → маска; D случайна на показ (детерминизм — через fixed_d)."""

    def __init__(self, manifest: pd.DataFrame, component: str = "O",
                 d_set=obs.D_SET, fixed_d: float | None = None, seed: int = 0):
        self.saos = manifest["sao"].to_numpy()
        self.component = component
        self.d_set = tuple(d_set)
        self.fixed_d = fixed_d
        self.seed = seed

    def __len__(self):
        return len(self.saos)

    def __getitem__(self, i: int):
        if self.fixed_d is not None:
            d = float(self.fixed_d)
        else:  # воспроизводимо при том же seed и номере показа
            d = self.d_set[np.random.default_rng((self.seed, i)).integers(len(self.d_set))]
        try:
            sao = dfm.read_sao(str(ROOT / self.saos[i]))
            y, lab = obs.oblique_masks_from_sao(sao, d, self.component)
            muf_f2 = lab.get("muf_F2", np.nan)
            muf_mh = lab.get("muf_MH", np.nan)
        except Exception:
            y, muf_f2, muf_mh = np.zeros((obs.NP, obs.NF), np.int8), np.nan, np.nan
        return (torch.from_numpy(np.ascontiguousarray(y, dtype=np.int8)), torch.tensor(d),
                torch.tensor(float(muf_f2)), torch.tensor(float(muf_mh)))


class ObliqueShardDataset(Dataset):
    """Материализованный НЗ-датасет (`pyon.oblique_dataset`): шарды npz → (маска O, маска X, метки).
    Шард распаковывается целиком при первом обращении и держится в кэше воркера; вместе с
    `ShardSampler` (обход по шардам) каждый шард распаковывается ровно один раз за эпоху."""

    def __init__(self, root, split: str, cache: int = 1):
        self.files = sorted(Path(root).glob(f"{split}_*.npz"))
        if not self.files:
            raise FileNotFoundError(f"нет шардов {split}_*.npz в {root}")
        self.sizes = []
        for f in self.files:
            with np.load(f) as z:
                self.sizes.append(int(len(z["idx"])))
        self.offsets = np.cumsum([0] + self.sizes)
        self.cache_size = max(1, cache)
        self._cache: dict = {}

    def __len__(self):
        return int(self.offsets[-1])

    def shard_of(self, i: int) -> int:
        return int(np.searchsorted(self.offsets, i, side="right") - 1)

    def _shard(self, k: int):
        if k not in self._cache:
            if len(self._cache) >= self.cache_size:
                self._cache.pop(next(iter(self._cache)))
            with np.load(self.files[k]) as z:
                self._cache[k] = (z["masks_o"], z["masks_x"], z["labels"], z["idx"])
        return self._cache[k]

    def __getitem__(self, i: int):
        k = self.shard_of(i)
        mo, mx, lab, _ = self._shard(k)
        j = int(i - self.offsets[k])
        return (torch.from_numpy(np.ascontiguousarray(mo[j])), torch.from_numpy(np.ascontiguousarray(mx[j])),
                torch.from_numpy(np.ascontiguousarray(lab[j])))


class ShardSampler(Sampler):
    """Порядок обхода шардового датасета: шарды в случайном порядке, внутри шарда — перемешивание
    (распаковка каждого шарда один раз за эпоху). `set_epoch(e)` меняет порядок."""

    def __init__(self, ds: ObliqueShardDataset, seed: int = 0, shuffle: bool = True):
        self.ds, self.seed, self.shuffle, self.epoch = ds, seed, shuffle, 0

    def set_epoch(self, e: int):
        self.epoch = e

    def __len__(self):
        return len(self.ds)

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        order = rng.permutation(len(self.ds.files)) if self.shuffle else np.arange(len(self.ds.files))
        for k in order:
            idx = np.arange(self.ds.offsets[k], self.ds.offsets[k + 1])
            if self.shuffle:
                rng.shuffle(idx)
            yield from idx.tolist()


class WithIndex(Dataset):
    """Обёртка: __getitem__ возвращает (*item, idx) — для заполнения RAM-кэша в тренировочном цикле."""

    def __init__(self, ds: Dataset):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i: int):
        return (*self.ds[i], i)


class BlockShuffleSampler(torch.utils.data.Sampler):
    """Перемешивание, дружелюбное к диску (корпус больше page cache, диск — HDD/QEMU):
    индексы делятся на блоки по `block` соседних строк манифеста (манифест отсортирован по
    станции и времени — соседние файлы лежат рядом на диске), блоки перемешиваются, внутри
    блока — тоже; `streams` блоков читаются вперемежку (round-robin), поэтому батч из 64
    образцов собирается из `streams` разных периодов/станций. Полностью случайный порядок
    = block >= n. Детерминирован по (seed, epoch): вызывать set_epoch(e)."""

    def __init__(self, n: int, block: int = 512, streams: int = 8, seed: int = 0):
        self.n, self.block, self.streams, self.seed, self.epoch = n, block, streams, seed, 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.n

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        blocks = [np.arange(i, min(i + self.block, self.n)) for i in range(0, self.n, self.block)]
        rng.shuffle(blocks)
        for b in blocks:
            rng.shuffle(b)
        out = []
        for k in range(0, len(blocks), self.streams):
            group = blocks[k:k + self.streams]
            L = max(len(b) for b in group)
            for j in range(L):
                for b in group:
                    if j < len(b):
                        out.append(int(b[j]))
        return iter(out)


def throughput(dl, n_batches: int = 20) -> float:
    """Образцов/с через DataLoader — dry-мера E0 (сравнивать с 2× скоростью шага GPU)."""
    it = iter(dl)
    next(it)                                   # прогрев воркеров вне замера
    t0, n = time.time(), 0
    for _ in range(n_batches):
        b = next(it)
        n += len(b[0])
    return n / (time.time() - t0)


# ============================================================================ E7: картинки и «Парус-А»
# research/09-finetune.md §2, §4. Каждый набор отдаёт (x uint8 [2,NH,NF], y int8 [NH,NF], p float32 [NH],
# r float32 [len(REF_CHARS)]) — r: эталонные характеристики того же сеанса (ARTIST из SAO или «Парус»),
# NaN, где нет. Ошибка чтения → пустой образец (как VerticalDataset), r — NaN.
REF_CHARS = ["foF2", "foF1", "foE", "foEs", "fmin", "fxI", "hF", "hF2", "hE", "hEs", "hmF2", "MUF3000"]
_SAO_KEYS = {"foF2": "foF2", "foF1": "foF1", "foE": "foE", "foEs": "foEs", "fmin": "fmin", "fxI": "fxI", "hF": "hF",
             "hF2": "hF2", "hE": "hE", "hEs": "hEs", "hmF2": "hmF2", "MUF3000": "MUF3000F2"}
E7_RAW = ROOT / "data/e7/raw"


def _empty():
    return (np.zeros((2, canon.NH, canon.NF), np.uint8), np.zeros((canon.NH, canon.NF), np.int8),
            np.full(canon.NH, np.nan, np.float32), np.full(len(REF_CHARS), np.nan, np.float32))


def ref_from_sao(sao: dict) -> np.ndarray:
    sc = sao.get("scaled")
    return np.array([float(sc.get(_SAO_KEYS[c], np.nan)) if sc is not None else np.nan for c in REF_CHARS], np.float32)


def ref_from_parus(sc: dict) -> np.ndarray:
    return np.array([float(sc.get(c, np.nan)) for c in REF_CHARS], np.float32)


_CALLS = [0]


def _rng(i: int):
    """Аугментации: генератор от зерна воркера, индекса и счётчика вызовов в воркере — при постоянных
    воркерах (кэши zip и шкал не теряются) аугментация образца всё равно меняется от эпохи к эпохе."""
    _CALLS[0] += 1
    return np.random.default_rng((torch.initial_seed() % 2 ** 31, int(i), _CALLS[0]))


class BlockMixSampler(Sampler):
    """Смесь источников ConcatDataset для чтения с HDD (research/09-finetune.md §6). Эпоха — блоки по `block`
    подряд идущих индексов (файлы лежат на диске в порядке манифеста — как BlockShuffleSampler статьи), число
    блоков источника пропорционально его доле `weights`. Блоки идут группами по `group`; внутри группы выдаются
    куски по `piece` подряд идущих индексов из блоков по очереди: диск читает подряд (group потоков), а пакет
    из batch образцов составлен из batch/piece кусков разных блоков — смешан по источникам и суткам
    (BatchNorm на пакетах из одного источника — не н.о.р. выборка, Ioffe 2017, §4.3; lit/finetune/Ioffe_2017_batch_renorm_nonIID_arXiv1702.03275.pdf)."""

    def __init__(self, sizes, weights, n: int, block: int = 2048, seed: int = 0, piece: int = 8, group: int = 8):
        self.sizes, self.n, self.block, self.seed, self.epoch = list(sizes), int(n), int(block), seed, 0
        self.piece, self.group = int(piece), int(group)
        w = np.asarray(weights, float)
        self.w = w / w.sum()
        self.off = np.concatenate([[0], np.cumsum(self.sizes)[:-1]])

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _blocks(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        out = []
        for size, w, off in zip(self.sizes, self.w, self.off):
            b = min(self.block, size)
            nb = int(np.ceil(self.n * w / b))
            for st in rng.integers(0, size - b + 1, nb):
                out.append((int(off + st), b))
        rng.shuffle(out)
        return out

    def __iter__(self):
        k, blocks = 0, self._blocks()
        for g in range(0, len(blocks), self.group):
            grp = blocks[g:g + self.group]
            pos = [0] * len(grp)
            while True:
                live = [q for q in range(len(grp)) if pos[q] < grp[q][1]]
                if not live:
                    break
                for q in live:
                    st, b = grp[q]
                    end = min(b, pos[q] + self.piece)
                    for j in range(st + pos[q], st + end):
                        if k >= self.n:
                            return
                        yield j
                        k += 1
                    pos[q] = end

    def __len__(self):
        return self.n


def _bytes(col) -> np.ndarray:
    """Строки столбца → numpy bytes (UTF-8). У элементов нет счётчиков ссылок: воркеры DataLoader (fork) читают их, не
    копируя страницы родителя (массив объектов str копировался бы постранично — рост памяти E7, 2026-12-04)."""
    return np.char.encode(pd.Series(col).fillna("").astype(str).to_numpy().astype("U"), "utf-8")


def _s(b) -> str:
    return b.decode("utf-8")


def _out(x, y, p, r):
    return (torch.from_numpy(np.ascontiguousarray(x, np.uint8)), torch.from_numpy(np.ascontiguousarray(y, np.int8)),
            torch.from_numpy(np.asarray(p, np.float32)), torch.from_numpy(np.asarray(r, np.float32)))


class PictureDataset(Dataset):
    """Картинка (GIRO DIDBase, Ion2Png, DIAS) ↔ SAO NOAA того же сеанса (pyon.corpus7)."""

    def __init__(self, df: pd.DataFrame, train: bool = False, echo=(30, 80), echo_eval: int = 50):
        self.img, self.sao = _bytes(df["img"]), _bytes(df["sao"])
        self.train, self.echo, self.echo_eval = train, echo, echo_eval

    def __len__(self):
        return len(self.img)

    def __getitem__(self, i: int):
        from PIL import Image
        from pyon import pictures
        try:
            im = np.asarray(Image.open(E7_RAW / _s(self.img[i])).convert("RGB"))
            v = int(_rng(i).integers(self.echo[0], self.echo[1] + 1)) if self.train else self.echo_eval
            x = pictures.decode(im, echo_value=v)[0]
            sao = dfm.read_sao(E7_RAW / _s(self.sao[i]))
            return _out(x, canon.masks_from_sao(sao), canon.profile_from_sao(sao), ref_from_sao(sao))
        except Exception:
            return _out(*_empty())


class ParusDataset(Dataset):
    """«Парус-А»: сырьё (.bin из годового zip) или картинка ИПГ того же сеанса ↔ разметка «Паруса»
    (псевдо-SAO из следов, Es и профиль из _sc.csv — pyon.parus)."""

    def __init__(self, df: pd.DataFrame, picture: bool = False, train: bool = False, jitter_db: float = 6.0,
                 zips: Path = ROOT / "data/parus/zips"):
        from pyon import parus
        self.zip, self.id = _bytes(df["zip"]), _bytes(df["id"])
        self.traces = _bytes(df["traces"] if "traces" in df else pd.Series(["F2o|F1o|Eo"] * len(df)))
        self.img = _bytes(df["img"]) if picture else None
        self.picture, self.train, self.jitter, self.zips = picture, train, jitter_db, zips
        # описи zip — здесь, в родительском процессе: воркеры наследуют их через fork без копирования
        self._zr = parus.ZipReader(zips).preload(np.unique(self.zip).astype(str)) if len(df) else parus.ZipReader(zips)

    def __len__(self):
        return len(self.zip)

    def __getitem__(self, i: int):
        from pyon import parus
        try:
            s = self._zr.session(_s(self.zip[i]), _s(self.id[i]), _s(self.traces[i]) or "F2o|F1o|Eo")
            off = parus.OFFSET_DB + (float(_rng(i).uniform(-self.jitter, self.jitter)) if self.train else 0.0)
            if self.picture:
                from PIL import Image
                from pyon import pictures
                x = pictures.decode(np.asarray(Image.open(E7_RAW / _s(self.img[i])).convert("RGB")), "ipg", offset_db=off)[0]
            else:
                x = parus.to_canon(parus.parse_bin(s["bin"]), offset_db=off)
            sc_text = s["scaled"].decode("utf-8", "replace") if s["scaled"] else ""
            sc = parus.parse_scaled(sc_text) if sc_text else {}
            sao = parus.pseudo_sao(s["traces"], sc, parus.profile_from_sc(sc_text) if sc_text else None)
            return _out(x, canon.masks_from_sao(sao), canon.profile_from_sao(sao), ref_from_parus(sc))
        except Exception:
            return _out(*_empty())


class RsfRefDataset(Dataset):
    """Повтор RSF/SBF статьи (VerticalDataset) + эталон ARTIST из колонок манифеста."""

    def __init__(self, df: pd.DataFrame):
        self.base = VerticalDataset(df)
        self.r = np.stack([pd.to_numeric(df[_SAO_KEYS[c] if _SAO_KEYS[c] in df else c], errors="coerce").to_numpy(np.float32)
                           if (_SAO_KEYS[c] in df or c in df) else np.full(len(df), np.nan, np.float32) for c in REF_CHARS], 1)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i: int):
        x, y, p = self.base[i]
        return x, y, p, torch.from_numpy(self.r[i])
