"""onto_cases.py — регрессионные сцены онтологии (копия сценариев pyon.validate.regression без
изменения содержания; вспомогательные построители _mode/_char/_vion импортируются из эталона).

Используется: python -m ionsvc.onto parity (совпадение GraphDB-пути с эталоном) и самопроверка
сервиса при старте (страница показывает «онтология: N/N»).
Элемент: (название, сцена, ожидаемые нарушения, ожидаемая гигиена, ожидаемые предупреждения).
"""
from __future__ import annotations

import numpy as np
from rdflib import Graph, Literal, RDF
from rdflib.namespace import XSD

from pyon import validate as vd
from pyon.validate import IONO, PYONTO, _char, _mode, _vion, dec


def _obion(g, name, gyro=0.8):
    ion = IONO[name]
    g.add((ion, RDF.type, IONO.ObliqueIonogram)); g.add((ion, IONO.hasGyroFrequency, dec(gyro)))
    return ion


def regression_cases():
    out = []

    def case(title, scene, expect_viol, expect_hyg=True, expect_warn=None):
        out.append((title, scene, expect_viol, expect_hyg, expect_warn))

    for name, expect in [("ground-A.ttl", []), ("ground-B.ttl", ["S1", "S2", "S6"]), ("ground-C.ttl", ["S3"])]:
        g = Graph(); g.parse(PYONTO / name)
        case(f"НЗ-эталон {name}", g, expect)

    g = Graph(); ion = IONO["vsA"]
    s = IONO["vsA_sess"]; g.add((s, RDF.type, IONO.VerticalSounding)); g.add((s, IONO.producesIonogram, ion))
    g.add((ion, RDF.type, IONO.Ionogram)); g.add((ion, IONO.hasGyroFrequency, dec(1.3)))
    _mode(g, "vsA__1", "1F2", 1, "F2", "ordinary", 8.2, 223)
    _mode(g, "vsA__1x", "1F2x", 1, "F2", "extraordinary", 8.86, 228)
    _mode(g, "vsA__2", "2F2", 2, "F2", "ordinary", 8.2, 2 * 223)
    _mode(g, "vsA__3", "3F2", 3, "F2", "ordinary", 8.2, 3 * 223)
    case("ВЗ корректная (VerticalIonogram выведен из сеанса)", g, [])

    g = Graph(); _obion(g, "obA")
    _mode(g, "obA__1", "1F2", 1, "F2", "ordinary", 8.00, 700)
    _mode(g, "obA__1x", "1F2x", 1, "F2", "extraordinary", 8.44, 700)
    case("НЗ корректная O/X-пара (S7)", g, [])

    g = Graph(); _obion(g, "obB")
    _mode(g, "obB__1", "1F2", 1, "F2", "ordinary", 8.44, 700)
    _mode(g, "obB__1x", "1F2x", 1, "F2", "extraordinary", 8.00, 700)
    case("НЗ O/X перепутаны", g, ["S7"], expect_warn=["S7w"])

    g = Graph(); _obion(g, "obC")
    _mode(g, "obC__1", "1F2", 1, "F2", "ordinary", 8.00, 700)
    _mode(g, "obC__1x", "1F2x", 1, "F2", "extraordinary", 12.00, 700)
    case("НЗ X-след слишком далеко от O", g, ["S7"])

    g = Graph(); _vion(g, "vsB")
    _mode(g, "vsB__1", "1F2", 1, "F2", "ordinary", 8.2, 2 * 223)
    _mode(g, "vsB__2", "2F2", 2, "F2", "ordinary", 8.2, 223)
    case("ВЗ кратник перепутан", g, ["S2", "V3"])

    g = Graph(); _vion(g, "vsC")
    _mode(g, "vsC__1", "1F2", 1, "F2", "ordinary", 8.2, 223)
    _mode(g, "vsC__1x", "1F2x", 1, "F2", "extraordinary", 10.7, 228)
    case("ВЗ неверное O/X-расщепление", g, ["V4"])

    g = Graph(); _vion(g, "vsN")
    _mode(g, "vsN__1", "1F2", 1, "F2", "ordinary", 8.2, 223)
    g.remove((IONO["vsN__1_m"], IONO.hasMOFValue, None))
    g.add((IONO["vsN__1_m"], IONO.hasMOFValue, Literal(np.float64(8.25), datatype=XSD.decimal)))
    case("numpy.float64 в литерале", g, [], expect_hyg=False)

    g = Graph(); _vion(g, "vsI")
    _mode(g, "vsI__1", "1F2", 1, "F2", "ordinary", 8.2, 223)
    g.add((IONO["vsI__1_m"], IONO.hasMOFValue, Literal("не измерено", datatype=XSD.decimal)))
    case("ill-typed decimal", g, [], expect_hyg=False)

    g = Graph()
    g.add((IONO.orph_tr, RDF.type, IONO.IonogramTrace))
    g.add((IONO.orph_c, RDF.type, IONO.CriticalFrequencyDatum))
    g.add((IONO.orph_c, IONO.hasNumericValue, dec(5.0)))
    case("сироты без привязки", g, [], expect_hyg=False)

    g = Graph(); _vion(g, "vsM")
    tr, mo = IONO.vsM_tr, IONO.vsM_m
    g.add((tr, RDF.type, IONO.IonogramTrace)); g.add((tr, IONO.isTraceIn, IONO.vsM)); g.add((tr, IONO.denotes, mo))
    g.add((mo, RDF.type, IONO.Mode_1F2))
    case("Mode_1F2 без признаков", g, [], expect_warn=["H5"])

    g = Graph(); _vion(g, "chA")
    _char(g, "chA", "chA_foE", "CriticalFrequencyDatum", "E", 3.0)
    _char(g, "chA", "chA_foF1", "CriticalFrequencyDatum", "F1", 4.5)
    _char(g, "chA", "chA_foF2", "CriticalFrequencyDatum", "F2", 8.0)
    _char(g, "chA", "chA_foEs", "LimitFrequencyDatum", "Es", 5.0)
    _char(g, "chA", "chA_fbEs", "BlanketingFrequencyDatum", "Es", 2.0)
    _char(g, "chA", "chA_fxI", "TopFrequencyDatum", "F", 8.7)
    case("характеристики корректные", g, [])

    g = Graph(); _vion(g, "chB")
    _char(g, "chB", "chB_foE", "CriticalFrequencyDatum", "E", 8.0)
    _char(g, "chB", "chB_foF2", "CriticalFrequencyDatum", "F2", 3.0)
    case("порядок критических частот", g, ["Q1"])

    g = Graph(); _vion(g, "chC")
    _char(g, "chC", "chC_foF2", "CriticalFrequencyDatum", "F2", 4.0)
    _char(g, "chC", "chC_foEs", "LimitFrequencyDatum", "Es", 7.0)
    case("ночной foEs выше foF2 — допустимо", g, [])

    g = Graph(); _vion(g, "chD")
    _char(g, "chD", "chD_foE", "CriticalFrequencyDatum", "E", 3.0)
    _char(g, "chD", "chD_foEs", "LimitFrequencyDatum", "Es", 2.5)
    _char(g, "chD", "chD_fbEs", "BlanketingFrequencyDatum", "Es", 2.0)
    case("условие G не оформлено", g, [], expect_warn=["Q7"])

    g = Graph(); _vion(g, "chE")
    _char(g, "chE", "chE_foF2", "CriticalFrequencyDatum", "F2", 10.0, err=0.15)
    case("foF2 10 МГц, ε=0,15 — точное по ±2 %", g, [])

    g = Graph(); _vion(g, "chF")
    _char(g, "chF", "chF_foF2", "CriticalFrequencyDatum", "F2", 4.0, err=0.15)
    case("foF2 4 МГц, ε=0,15 без U", g, [], expect_warn=["Q5"])

    g = Graph(); _vion(g, "chG")
    _char(g, "chG", "chG_foF2", "CriticalFrequencyDatum", "F2", None)
    case("значение отсутствует без причины", g, ["Q8"])

    g = Graph(); _vion(g, "chH")
    _char(g, "chH", "chH_foF2", "CriticalFrequencyDatum", "F2", None, dletters=["DL_G"], cause="NVC_3")
    case("буква G при причине 3", g, [], expect_warn=["Q10"])
    return out
