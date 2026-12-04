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
                with tf.extractfile(m) as f, open(dst, "wb") as w:
                    data = f.read()
                    w.write(data)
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
