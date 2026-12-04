"""lowell.py — совместимость: декодер картинок Lowell перенесён в pyon.pictures (2026-12-04)."""
from __future__ import annotations

from pyon import pictures

ECHO_VALUE = pictures.ECHO_VALUE


def frame(im):
    return pictures.frame(im)


def is_lowell(im) -> bool:
    return pictures.detect(im) == "lowell"


def axes(im):
    return pictures.axes(im, "lowell")


def decode(im, value: int = ECHO_VALUE):
    x, pts, meta = pictures.decode(im, "lowell", echo_value=value)
    return x, {"f": meta["f_range"], "h": meta["h_range"], "fit_residual": meta["fit_residual"],
               "labels": meta["labels"], "points": pts}
