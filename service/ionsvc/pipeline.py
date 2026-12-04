"""pipeline.py — ионограмма → разметка → характеристики → проверка и исправление онтологией.

Числа совпадают с конвейером статьи (pyon.external_test / pyon.training.predict / char_table / gates):
  * вход — каноническая матрица uint8 [2, 128, 128] → float / 255;
  * сеть U-Net (веса config.WEIGHTS), float32 без autocast, разметка = argmax по классам;
  * голова профиля → fp(h) (NaN, где достоверность < 0.5) и hmF2 прямой регрессии;
  * характеристики — pyon.scaler.scale_vertical; сцена для онтологии — pyon.gates.vertical_scene;
  * проверка — ionsvc.onto.Checker (GraphDB + pyshacl, совпадает с pyon.validate на 21 сценарии);
  * при нарушении — исправление как в pyon.repair (снять F1 → E → Es → F1+E), первое бесконфликтное.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from ionsvc import config
from pyon import canon, gates, scaler
from pyon.models import UNet

VARIANT_COORDS = {"baseline": False, "hinge": False, "lognorm": False, "coords": True}   # pyon.training.VARIANTS
REPAIRS = [("снять F1", ["F1"]), ("снять E", ["E"]), ("снять Es", ["Es"]), ("снять F1 и E", ["F1", "E"])]
LAYER_RU = {"F2": "F2", "F1": "F1", "E": "E", "Es": "Es"}


@dataclass
class Sounding:
    """Вход конвейера: каноническая матрица и всё, что о ней известно."""
    x: np.ndarray                                   # uint8 [2, NH, NF]
    source: str                                     # RSF | SBF | ПАРУС | КАРТИНКА-ИПГ | КАРТИНКА-LOWELL
    name: str = ""
    station: str | None = None
    station_name: str | None = None
    time: str | None = None                         # ISO, UT
    lat: float | None = None
    lon: float | None = None
    gyro: float = 1.3
    gyro_src: str = "по умолчанию 1,3 МГц"
    reference: dict | None = None                   # характеристики эталонного автоскейлера
    reference_name: str | None = None               # ARTIST | Парус-А
    ref_traces: dict = field(default_factory=dict)  # слой → (f МГц, h′ км)
    ref_profile: tuple | None = None                # (fp МГц, h км) профиля эталона
    points: dict | None = None                      # эхо в исходном разрешении для рисунка: pol, f, h, v∈[0,1]
    notes: list = field(default_factory=list)
    files: list = field(default_factory=list)


class Engine:
    def __init__(self, weights=config.WEIGHTS, device: str = config.DEVICE, ontology: bool = True, checker=None):
        self.dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        ck = torch.load(weights, map_location=self.dev, weights_only=True)
        c = ck["cfg"]
        self.cfg, self.epoch, self.weights = c, ck.get("epoch"), str(weights)
        self.net = UNet(2, len(canon.CLASSES), base=c["base"], depth=c["depth"], norm=c.get("norm", "batch"),
                        dropout=c.get("dropout", 0.0), skip=c.get("skip", True),
                        coords=VARIANT_COORDS.get(c.get("variant", "baseline"), False),
                        profile=c.get("profile", False)).to(self.dev)
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.checker = checker                                  # общий контур для нескольких сетей сервиса
        if ontology and checker is None:
            from ionsvc.onto import Checker
            self.checker = Checker()

    @torch.no_grad()
    def infer(self, X: np.ndarray, batch: int = 128):
        """X uint8 [N, 2, H, W] → (pm int8 [N, H, W], prof float32 [N, 3, H]: fp, p_valid, доля hmF2)."""
        pms, profs = [], []
        for k in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[k:k + batch])).to(self.dev).float().div_(255)
            lg, pr = self.net(xb, profile=True)
            pms.append(lg.float().argmax(1).to(torch.int8).cpu())
            profs.append(torch.stack([pr[:, 0], torch.sigmoid(pr[:, 1]), pr[:, 2]], 1).float().cpu())
        return torch.cat(pms).numpy(), torch.cat(profs).numpy()

    @staticmethod
    def characteristics(pm: np.ndarray, prof: np.ndarray, gyro: float) -> tuple[dict, np.ndarray, float]:
        fp = prof[0].astype(float).copy()
        fp[prof[1] < 0.5] = np.nan
        hm = float(canon.H_MIN + prof[2, 0] * (canon.H_MAX - canon.H_MIN))
        return scaler.scale_vertical(pm, fp, f_b=float(gyro), hm_f2=hm), fp, hm

    def check(self, pm: np.ndarray, sid: str, gyro: float, meta: dict | None = None, keep: bool = True) -> dict:
        return self.checker.check(gates.vertical_scene(pm, sid, gyro), sid=sid, keep=keep, meta=meta or {})

    def repair(self, pm: np.ndarray, sid: str, gyro: float) -> tuple[np.ndarray, str | None, list]:
        tried = []
        for k, (title, layers) in enumerate(REPAIRS):
            cand = pm.copy()
            for layer in layers:
                cand[cand == canon.CLASSES.index(layer)] = 0
            if np.array_equal(cand, pm):
                continue
            r = self.check(cand, f"{sid}-r{k + 1}", gyro, keep=False)
            tried.append((title, sorted({m.split(':')[0] for m in r["violations"]})))
            if r["hygiene_ok"] and not r["violations"]:
                return cand, title, tried
        return pm, None, tried

    def run(self, s: Sounding, sid: str) -> dict:
        t = {"start": time.perf_counter()}
        pm, prof = self.infer(s.x[None])
        pm, prof = pm[0], prof[0]
        t["model"] = time.perf_counter()
        chars, fp, hm = self.characteristics(pm, prof, s.gyro)
        t["scaler"] = time.perf_counter()
        out = {"pm": pm, "prof": prof, "fp": fp, "chars": chars, "pm_final": pm, "chars_final": chars,
               "onto": None, "repair": None}
        if self.checker is not None:
            meta = {k: v for k, v in {"source": s.source, "station": s.station, "time": s.time, "file": s.name,
                                       "model": self.weights.rsplit("/runs/", 1)[-1]}.items() if v}
            v = self.check(pm, sid, s.gyro, meta)
            out["onto"] = v
            if v["hygiene_ok"] and v["violations"]:
                fixed, title, tried = self.repair(pm, sid, s.gyro)
                out["repair"] = {"applied": title, "tried": tried}
                if v.get("scene_iri"):
                    self.checker.annotate(sid, repairApplied=title or "не удалось")
                if title:
                    out["pm_final"] = fixed
                    out["chars_final"], _, _ = self.characteristics(fixed, prof, s.gyro)
        t["ontology"] = time.perf_counter()
        out["ms"] = {"model": 1e3 * (t["model"] - t["start"]), "scaler": 1e3 * (t["scaler"] - t["model"]),
                     "ontology": 1e3 * (t["ontology"] - t["scaler"])}
        return out


def finite(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)
