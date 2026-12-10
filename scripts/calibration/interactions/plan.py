"""Декартовы планы с неизменными контрольными профилями OFAT."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

from comp_ret_004_grid import GRAPH_METHODS
from calibration.ofat_plan import EXPERIMENTS as OFAT_EXPERIMENTS, baseline, trials as ofat_trials, Trial


ROOT = Path(__file__).resolve().parents[3]
SOURCE = "0b0852de7fbe22888f21d44097581b4104220fe9"
SCHEMA = "comp-ret-005-interactions-v1"
DEFAULT_OUTPUT = ROOT / "artifacts/comparison/COMP-RET-005-INTERACTIONS"
OFAT_OUTPUT = ROOT / "artifacts/comparison/COMP-RET-004-OFAT"
DEFAULT_CACHE = OFAT_OUTPUT / "cache"
PUBLISHED_OFAT = ROOT / "reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1"
PUBLICATION = ROOT / "reports/retrieval/comp-ret-005-interactions-corpus200-hop-extension-v1"


@dataclass(frozen=True)
class Experiment:
    directory: str
    methods: tuple
    axes: tuple


EXPERIMENTS = {
    "EXP-13": Experiment("exp_13_paths_budget", GRAPH_METHODS,
                         (("paths", (5, 50, 75, 100), 5), ("budget", (4096, 8192, 16384), 4096))),
    "EXP-14": Experiment("exp_14_entities_paths", ("graph",),
                         (("initial_entities", (10, 20, 32), 20), ("paths", (5, 50, 75, 100), 5))),
    "EXP-15": Experiment("exp_15_candidates_paths", ("graph",),
                         (("candidates", (200, 400, 800), 200), ("paths", (5, 50, 75), 5))),
}


def trials(experiment, methods):
    spec = EXPERIMENTS[experiment]
    (first, xs, x0), (second, ys, y0) = spec.axes
    output = []
    for method in spec.methods:
        if method not in methods:
            continue
        control = baseline(method)
        if (control[first], control[second]) != (x0, y0):
            raise ValueError(f"{experiment}: изменён контроль OFAT {method}")
        output.extend(Trial(f"{method}-{first}{x}-{second}{y}", control | {first: x, second: y})
                      for x, y in product(xs, ys))
    return tuple(output)


def configuration(experiment, items):
    spec = EXPERIMENTS[experiment]
    fields = tuple(field for field, _, _ in spec.axes)
    return dict(experiment=experiment, directory=spec.directory, axis=" × ".join(fields),
                axes=[dict(field=field, values=list(values), control=control)
                      for field, values, control in spec.axes],
                profiles=[dict(item.record(), coordinates={field: item.profile[field] for field in fields})
                          for item in items],
                baselines={method: Trial(method, baseline(method)).key
                           for method in spec.methods if any(item.method == method for item in items)},
                calibration_questions=300, independent_holdout=False, source_revision=SOURCE)


def plan_counts(jobs, questions=300):
    ofat = {trial.key for name in OFAT_EXPERIMENTS for trial in ofat_trials(name, GRAPH_METHODS)}
    keys = {trial.key for items in jobs.values() for trial in items}
    logical = sum(len(items) for items in jobs.values())
    overlap = len(keys & ofat)
    return dict(logical_configurations=logical, unique_configurations=len(keys),
                duplicate_configurations=logical - len(keys), ofat_matching_configurations=overlap,
                questions=questions, unique_question_profiles=len(keys) * questions,
                potentially_reusable_ofat_question_profiles=overlap * questions,
                question_profiles_outside_ofat=(len(keys) - overlap) * questions,
                experiments={name: len(items) for name, items in jobs.items()})


def select_jobs(names=EXPERIMENTS, methods=GRAPH_METHODS):
    jobs = {name: trials(name, methods) for name in EXPERIMENTS if name in names}
    return {name: items for name, items in jobs.items() if items}
