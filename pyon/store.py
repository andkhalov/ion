"""store.py — чтение ионограмм из хранилища `ionogram` (RustFS на 192.168.88.89), только чтение
(research/09-finetune.md §2, service/docs/01-data.md).

Два пути доступа (памятка — ~/.config/scilib/IONOGRAM_ACCESS.md):
  * даталоадер http://192.168.88.89:9100 — файл по исходному пути на диске, без реквизитов;
  * S3 напрямую (бакет `ionogram`, пользователь только на чтение) — для описи и больших объёмов.
Реквизиты S3 читаются из ~/.config/scilib/ionogram-s3-ro.cred и в код/вывод не попадают.

Нагрузка: у даталоадера один процесс на VM с 2 ГБ памяти — не больше 32 одновременных запросов
(здесь всё последовательно); тысячи мелких файлов — через /bundle, а не поштучно.
Копия данных в S3 единственная: никаких записывающих вызовов в модуле нет.
"""
from __future__ import annotations

import io
import tarfile
from pathlib import Path

import requests

LOADER = "http://192.168.88.89:9100"
CRED = Path.home() / ".config/scilib/ionogram-s3-ro.cred"
_http = requests.Session()


def s3_client():
    """boto3-клиент S3 и имя бакета (реквизиты — из cred-файла)."""
    import boto3
    from botocore.config import Config
    c = dict(line.rstrip("\n").split("=", 1) for line in CRED.open() if "=" in line)
    cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"},
                 request_checksum_calculation="when_required",
                 response_checksum_validation="when_required", retries={"max_attempts": 5})
    cli = boto3.client("s3", endpoint_url=c["endpoint"], region_name="us-east-1",
                       aws_access_key_id=c["access_key"], aws_secret_access_key=c["secret_key"],
                       config=cfg)
    return cli, c["bucket"]


def ls(dir: str = "", limit: int = 10000) -> dict:
    """Подкаталоги и файлы прямо в каталоге; листает курсор `next` до конца."""
    out, after = {"dirs": [], "files": []}, None
    while True:
        p = {"dir": dir, "limit": limit} | ({"after": after} if after else {})
        d = _http.get(f"{LOADER}/ls", params=p, timeout=120).json()
        out["dirs"] += d.get("dirs", [])
        out["files"] += d.get("files", [])
        after = d.get("next")
        if not after:
            return out


def get(path: str, start: int | None = None, end: int | None = None) -> bytes:
    """Содержимое файла (или байты start..end включительно)."""
    h = {"Range": f"bytes={start}-{end}"} if start is not None else {}
    r = _http.get(f"{LOADER}/file/{path}", headers=h, timeout=600)
    r.raise_for_status()
    return r.content


def size(path: str) -> int:
    r = _http.head(f"{LOADER}/file/{path}", timeout=60)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def bundle(paths: list[str]) -> dict[str, bytes]:
    """До 20 000 файлов одним tar-потоком → {путь: байты}; ненайденные — в ключе MISSING.txt."""
    r = _http.post(f"{LOADER}/bundle", json={"paths": paths}, timeout=1800)
    r.raise_for_status()
    out = {}
    with tarfile.open(fileobj=io.BytesIO(r.content)) as tf:
        for m in tf.getmembers():
            if m.isfile():
                out[m.name] = tf.extractfile(m).read()
    return out


def bundle_to_dir(paths: list[str], root: Path, timeout: int = 3600) -> tuple[int, int]:
    """То же, но потоком прямо на диск: root/<исходный путь>. → (записано файлов, байт).
    Существующие файлы перезаписываются тем же содержимым (идемпотентно)."""
    n = nbytes = 0
    with _http.post(f"{LOADER}/bundle", json={"paths": paths}, timeout=timeout, stream=True) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        with tarfile.open(fileobj=r.raw, mode="r|") as tf:
            for m in tf:
                if not m.isfile() or m.name == "MISSING.txt":
                    continue
                dst = Path(root) / m.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as f:
                    data = f.read()                       # целиком до записи: обрыв потока не оставит обрезок
                if len(data) != m.size:
                    raise IOError(f"{m.name}: прочитано {len(data)} из {m.size} байт")
                part = dst.with_name(dst.name + ".part")
                part.write_bytes(data)
                part.replace(dst)
                n += 1
                nbytes += len(data)
    return n, nbytes


class RangeFile(io.RawIOBase):
    """Файл даталоадера как seekable-поток с чтением по Range: оглавление zip-архива на сотни
    мегабайт читается без скачивания архива целиком (zipfile.ZipFile(RangeFile(path)))."""

    def __init__(self, path: str):
        self.path, self.pos, self.n = path, 0, size(path)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off, io.SEEK_END: self.n + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.n or len(b) == 0:
            return 0
        end = min(self.n, self.pos + len(b)) - 1
        data = get(self.path, self.pos, end)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


# ----------------------------------------------------------------------------- S3 напрямую (SigV4, без boto3)
# Для больших и разреженных выборок: даталоадер собирает tar из сотен пакетов и рвёт поток по таймауту
# (опыт 2026-12-04 на картинках ИПГ), а прямой ranged GET к объектам-пакетам по описи этого не делает.
def _cred() -> dict:
    return dict(line.rstrip("\n").split("=", 1) for line in CRED.open() if "=" in line)


def _sign_get(c: dict, key: str) -> tuple[str, dict]:
    import datetime as _dt
    import hashlib
    import hmac
    from urllib.parse import quote
    host = c["endpoint"].split("://", 1)[1].rstrip("/")
    t = _dt.datetime.now(_dt.timezone.utc)
    amz, ds = t.strftime("%Y%m%dT%H%M%SZ"), t.strftime("%Y%m%d")
    uri = "/" + quote(f"{c['bucket']}/{key}", safe="/-_.~")
    ph = hashlib.sha256(b"").hexdigest()
    ch = f"host:{host}\nx-amz-content-sha256:{ph}\nx-amz-date:{amz}\n"
    sh = "host;x-amz-content-sha256;x-amz-date"
    scope = f"{ds}/us-east-1/s3/aws4_request"
    sts = "\n".join(["AWS4-HMAC-SHA256", amz, scope, hashlib.sha256("\n".join(["GET", uri, "", ch, sh, ph]).encode()).hexdigest()])
    k = ("AWS4" + c["secret_key"]).encode()
    for part in (ds, "us-east-1", "s3", "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    hdr = {"Authorization": f"AWS4-HMAC-SHA256 Credential={c['access_key']}/{scope}, SignedHeaders={sh}, Signature={sig}",
           "x-amz-date": amz, "x-amz-content-sha256": ph}
    return c["endpoint"].rstrip("/") + uri, hdr


def s3_range(key: str, start: int, end: int, c: dict | None = None, http=None) -> bytes:
    c = c or _cred()
    url, hdr = _sign_get(c, key)
    hdr["Range"] = f"bytes={start}-{end}"
    r = (http or _http).get(url, headers=hdr, timeout=600)
    r.raise_for_status()
    if len(r.content) != end - start + 1:
        raise IOError(f"{key}: получено {len(r.content)} из {end - start + 1} байт")
    return r.content


def download_direct(paths: list[str], root: Path, db: Path, workers: int = 8, merge_gap: int = 256 << 10,
                    max_span: int = 64 << 20, log=print) -> tuple[int, int]:
    """Файлы по описи (files: archive_id, data_offset, size; archives: key) → root/<путь>.
    Соседние файлы одного объекта объединяются в диапазоны (зазор ≤ merge_gap, длина ≤ max_span)."""
    import sqlite3
    import threading
    import time as _time
    from concurrent.futures import ThreadPoolExecutor
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    keys = dict(con.execute("SELECT id, key FROM archives").fetchall())
    rows = []
    for k in range(0, len(paths), 900):
        part = paths[k:k + 900]
        rows += con.execute("SELECT path, archive_id, data_offset, size FROM files WHERE path IN (%s)" % ",".join("?" * len(part)), part).fetchall()
    by: dict = {}
    for p, aid, off, sz in rows:
        by.setdefault(aid, []).append((off, sz, p))
    spans = []
    for aid, items in by.items():
        items.sort()
        cur = [items[0]]
        for it in items[1:]:
            s0, e_prev = cur[0][0], cur[-1][0] + cur[-1][1]
            if it[0] - e_prev <= merge_gap and it[0] + it[1] - s0 <= max_span:
                cur.append(it)
            else:
                spans.append((keys[aid], cur)); cur = [it]
        spans.append((keys[aid], cur))
    c, lock, tot, t0 = _cred(), threading.Lock(), [0, 0], _time.time()
    local = threading.local()

    def job(sp):
        key, items = sp
        http = getattr(local, "http", None) or requests.Session()
        local.http = http
        s0, e0 = items[0][0], items[-1][0] + items[-1][1] - 1
        for attempt in range(5):
            try:
                blob = s3_range(key, s0, e0, c, http)
                break
            except Exception as e:
                log(f"  {key} [{s0}-{e0}]: попытка {attempt + 1}: {type(e).__name__}: {str(e)[:100]}")
                _time.sleep(5 * (attempt + 1))
        else:
            return 0, 0
        n = nb = 0
        for off, sz, p in items:
            dst = Path(root) / p
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = dst.with_name(dst.name + ".part")
            part.write_bytes(blob[off - s0: off - s0 + sz])
            part.replace(dst)
            n += 1; nb += sz
        with lock:
            tot[0] += n; tot[1] += nb
            if tot[0] // 20000 != (tot[0] - n) // 20000:
                dt = _time.time() - t0
                log(f"  {tot[0]}/{len(rows)} файлов, {tot[1] / 1e9:.2f} ГБ, {tot[0] / dt:.0f} ф/с, {tot[1] / 1e6 / dt:.1f} МБ/с")
        return n, nb
    log(f"  прямой S3: {len(rows)} файлов в {len(spans)} диапазонах {len(by)} объектов")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, spans))
    return tot[0], tot[1]
