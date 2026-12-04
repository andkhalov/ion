"""s3io.py — перенесён в pyon.store (2026-12-04); оставлен как ссылка для скриптов service/."""
from pyon.store import CRED, LOADER, RangeFile, bundle, bundle_to_dir, get, ls, s3_client, size  # noqa: F401
