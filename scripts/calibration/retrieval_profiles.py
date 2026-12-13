"""Загрузка утверждённых профилей для сравнительных экспериментов."""

import json
from pathlib import Path

from comp_ret_004_grid import ARCHITECTURES
from .ofat_plan import digest, selected_profiles


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "config/retrieval_profiles_frozen.json"


def load_frozen_profiles(path=REGISTRY):
    """Возвращает шесть профилей в формате Trial, используемом runner OFAT."""
    data = json.loads(path.read_bytes())
    if (data.get("schema"), data.get("status"), data.get("approval", {}).get("calibration_closed")) != (
            "retrieval-profiles-frozen-v1", "FROZEN", True):
        raise ValueError("Ожидается утверждённый реестр с закрытой калибровкой")
    rows = data["profiles"]
    if [row["architecture"] for row in rows] != list(ARCHITECTURES):
        raise ValueError("Ожидается ровно один профиль для каждой из шести архитектур")
    if digest(rows) != data["selection_snapshot"]["profiles_sha256"]:
        raise ValueError("Хеш утверждённых параметров не совпал")

    projected = []
    for row in rows:
        params = dict(row["parameters"])
        if "dense_weight" in params:
            weight = params.pop("dense_weight")
            if type(weight) is not float or weight != 1.0:
                raise ValueError("Вес Dense закреплён равным 1.0")
        projected.append(dict(row, parameters=params))
    items = selected_profiles({"profiles": projected})
    for row, item in zip(rows, items, strict=True):
        # Пропущенный параметр меняет хеш даже при совпадении со значением по умолчанию.
        if digest(dict(row["parameters"], method=row["architecture"])) != item.key:
            raise ValueError(f"{item.name}: все параметры должны быть заданы явно и в точной форме")
    return items
