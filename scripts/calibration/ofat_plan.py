"""Контрольные профили и неизменяемый план независимых экспериментов."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re

from comp_ret_004_grid import ARCHITECTURES, FULL, GRAPH_METHODS, REDUCED, control_profile


@dataclass(frozen=True)
class Experiment:
    directory: str
    axis: str
    methods: tuple
    values: tuple


AXES = REDUCED.axes() | {"budget": REDUCED.budget}
EXPERIMENTS = {
    f"EXP-{i:02}": Experiment(f"exp_{i:02}_{slug}", axis, methods, AXES[axis])
    for i, (slug, axis, methods) in enumerate((
        ("cosine", "cosine", GRAPH_METHODS),
        ("initial_entities", "initial_entities", GRAPH_METHODS),
        ("bfs_depth", "bfs_depth", GRAPH_METHODS),
        ("bfs_neighbors", "neighbors", GRAPH_METHODS),
        ("bfs_edges", "edges", GRAPH_METHODS),
        ("bfs_candidates", "candidates", GRAPH_METHODS),
        ("paths", "paths", GRAPH_METHODS),
        ("top_k", "top_k", ARCHITECTURES),
        ("context_budget", "budget", ARCHITECTURES),
        ("rrf_k", "rrf_k", ("hybrid", "hybrid_graph", "full_hybrid_graph")),
        ("graph_weight", "graph_weight", ("hybrid_graph", "full_hybrid_graph")),
        ("bm25_weight", "bm25_weight", ("hybrid", "full_hybrid_graph")),
    ), 1)
}


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def baseline(method):
    return control_profile(method)


@dataclass(frozen=True)
class Trial:
    name: str
    profile: dict
    value: int | float | None = None

    @property
    def key(self):
        return digest(self.profile)

    @property
    def method(self):
        return self.profile["method"]

    def record(self):
        return dict(name=self.name, key=self.key, method=self.method, value=self.value,
                    profile=self.profile, control=self.profile == baseline(self.method))


def trials(experiment, methods):
    spec = EXPERIMENTS[experiment]
    return tuple(
        Trial(f"{method}-{value:g}", baseline(method) | {spec.axis: value}, value)
        for method in methods if method in spec.methods for value in spec.values
    )


def controls(methods):
    return tuple(Trial(f"{method}-baseline", baseline(method)) for method in methods)


def plan_counts(experiments, methods, questions=300):
    blocks = {name: trials(name, methods) for name in experiments}
    active = {item.method for block in blocks.values() for item in block}
    keys = {item.key for block in blocks.values() for item in block}
    if not {item.key for item in controls(sorted(active))} <= keys:
        raise ValueError("Контроль отсутствует среди значений исследуемой оси")
    logical = sum(map(len, blocks.values()))
    return dict(logical_configurations=logical, unique_configurations=len(keys), questions=questions,
                question_configurations=len(keys) * questions,
                experiments={name: len(configs) for name, configs in blocks.items()})


def selected_profiles(payload, methods=ARCHITECTURES):
    if not isinstance(payload, dict) or set(payload) != {"profiles"}:
        raise ValueError("Ожидается объект JSON с единственным полем profiles")
    profiles = payload["profiles"]
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("profiles должен быть непустым массивом")
    result, names = [], {item.name.casefold() for item in controls(ARCHITECTURES)}
    for row in profiles:
        if not isinstance(row, dict) or set(row) != {"name", "architecture", "parameters"}:
            raise ValueError("Профиль должен содержать name, architecture и parameters")
        name, method, params = (row[key] for key in ("name", "architecture", "parameters"))
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
            raise ValueError("Допустимы латинские буквы, цифры, дефис и подчёркивание в name")
        if name.casefold() in names:
            raise ValueError(f"Повтор имени профиля: {name}")
        names.add(name.casefold())
        if method not in ARCHITECTURES or not isinstance(params, dict):
            raise ValueError(f"{name}: неизвестная архитектура или неверный объект parameters")
        full = FULL.axes() | {"budget": FULL.budget}
        allowed_axes = {item.axis: tuple(sorted(set(item.values) | set(full[item.axis])))
                        for item in EXPERIMENTS.values() if method in item.methods}
        profile = baseline(method)
        for field, value in params.items():
            if field not in allowed_axes:
                raise ValueError(f"{name}: параметр {field} не применим к {method}")
            options = allowed_axes[field]
            numeric = type(value) is int or (type(value) is float and math.isfinite(value))
            if not numeric or (type(options[0]) is int and type(value) is not int) or value not in options:
                raise ValueError(f"{name}: допустимые значения {field}: {options}")
            profile[field] = options[options.index(value)]
        if method in methods:
            result.append(Trial(name, profile))
    if not result:
        raise ValueError("Нет профилей для выбранных архитектур")
    return tuple(result)
