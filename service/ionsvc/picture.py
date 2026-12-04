"""picture.py — картинка ионограммы → сеанс сервиса. Декодеры — pyon.pictures (тот же код, что в обучении E7):
ИПГ, Lowell (Ion2Png, портал GIRO DIDBase), DIAS. Здесь — только имя файла (станция, время) и пояснения.
"""
from __future__ import annotations

import io
import re
from datetime import datetime, timedelta

import numpy as np
from PIL import Image

from pyon import pictures


class Unsupported(ValueError):
    pass


NAMES = [  # (шаблон имени, разбор → (станция, datetime))
    (re.compile(r"(\d{5})-(\d{14})"), lambda m: (m.group(1), datetime.strptime(m.group(2), "%Y%m%d%H%M%S"))),          # ИПГ
    (re.compile(r"([A-Z0-9]{5})-(\d{4})-(\d{2})-(\d{2})T(\d{2})-(\d{2})-(\d{2})"),
     lambda m: (m.group(1), datetime(*map(int, m.groups()[1:])))),                                                    # GIRO
    (re.compile(r"([A-Z0-9]{5})_(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})"),
     lambda m: (m.group(1), datetime(int(m.group(2)), 1, 1) + timedelta(days=int(m.group(3)) - 1, hours=int(m.group(4)),
                                                                          minutes=int(m.group(5)), seconds=int(m.group(6))))),  # NOAA
]
SOURCE = {"ipg": "КАРТИНКА-ИПГ", "lowell": "КАРТИНКА-LOWELL", "dias": "КАРТИНКА-DIAS"}
QUALITY = {
    "ipg": "точность по картинке ИПГ: медиана |ΔfoF2| 0,15 МГц, грубых 31 % против разметки «Паруса» (бенчмарк 2020–2025; у RSF 2 %)",
    "lowell": "точность по картинке Lowell: медиана |ΔfoF2| 0,065–0,105 МГц, грубых 8–9 % против ARTIST "
              "(у RSF того же сеанса 0,04–0,07 и 2 %; docs/03-benchmarks.md)",
    "dias": "картинка DIAS: точность сети без дообучения не измерялась (этап E7, research/09-finetune.md)",
}


def parse_name(name: str):
    for rx, f in NAMES:
        m = rx.search(name)
        if m:
            st, t = f(m)
            return st, t.isoformat()
    return None, None


def load(name: str, data: bytes):
    from ionsvc.formats import station_info
    from ionsvc.pipeline import Sounding
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as e:
        raise Unsupported(f"картинка не открывается: {e}") from e
    im = np.asarray(img.convert("RGB"))
    layout, fr = pictures.detect(im, with_frame=True)
    if layout is None:
        raise Unsupported(f"макет картинки {im.shape[1]}×{im.shape[0]} не распознан: поддерживаются ИПГ («Парус-А»), "
                          "Lowell (Ion2Png, GIRO DIDBase) и DIAS")
    try:
        x, pts, meta = pictures.decode(im, layout)
    except ValueError as e:
        raise Unsupported(str(e)) from e
    code, t = parse_name(name)
    st = station_info(code)
    s = Sounding(x=x, source=SOURCE[layout], name=name, station=code, station_name=st.get("name"), time=t,
                 lat=st.get("lat"), lon=st.get("lon"), files=[name], points=pts)
    if st.get("gyro"):
        s.gyro, s.gyro_src = st["gyro"], f"станция {st.get('ursi', code)} (медиана SAO корпуса)"
    if code is None:
        s.notes.append("станция и время не определены по имени файла")
    if layout == "ipg":
        s.notes.append("вход восстановлен с картинки ИПГ: 10–11 ступеней цвета вместо амплитуд, разрешение 0,023 МГц × 1,6 км")
    else:
        s.notes.append(f"вход восстановлен с картинки {layout}: оси {meta['f_range'][0]:.2f}–{meta['f_range'][1]:.2f} МГц × "
                       f"{meta['h_range'][0]:.0f}–{meta['h_range'][1]:.0f} км (подписей {meta['labels']['f']} + {meta['labels']['h']}); "
                       "амплитуды на картинке нет — эхо одной яркости")
    s.notes.append(QUALITY[layout])
    return s
