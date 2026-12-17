"""Аудит сохранённых решений и слепые пакеты кандидатов."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from calibration.comp_ret_010_protocol import read_csv
from calibration.comp_ret_010b_archive import key_for
from calibration.ofat_plan import digest
from calibration.ofat_report import cohorts, save_json, write_csv


FIELDS = ("candidate_id", "question_ru", "candidate_en", "candidate_sha256", "label", "error_category", "comment")
RULES = (
    "OUTPUT_FORMAT", "SCIENTIFIC_TERM", "OFF_TARGET_LANGUAGE", "NUMERIC_VALUE_OR_RANGE", "UNIT_OR_PERCENT",
    "NEGATION", "NEGATION_SCOPE", "NEGATION_ATTACHMENT", "DIRECTION_CHANGE", "DIRECTION_ACTIVITY",
    "CAUSAL_ENDPOINTS", "EXTRA_SENTENCE", "ADDED_EXPLANATION",
)


def sets_for(meta):
    return (*((meta["split"], hop) for hop in cohorts(meta)), *(("ALL_DESCRIPTIVE", hop) for hop in cohorts(meta)))


def candidate_id(question, text):
    return digest(["comp-ret-010b-blind", question, text])


def packets(archive, control_per_stratum=3):
    packets_by_split = defaultdict(dict)
    control = defaultdict(list)
    reasons = defaultdict(set)

    def add(qid, question, text, reason):
        split = archive.meta[qid]["split"]
        key = candidate_id(question, text)
        packets_by_split[split][key] = dict(candidate_id=key, question_ru=question, candidate_en=text,
                                           candidate_sha256=digest(text), label="", error_category="", comment="")
        reasons[split, key].add(reason)

    for qid, meta in archive.meta.items():
        before, after = (archive.translations[qid, m] for m in ("A0", "A1"))
        first = after["attempts"][0]["raw_translation"]
        if (before["status"] == "PASS") != (after["status"] == "PASS"):
            add(qid, after["question_ru"], first, "validator_disagreement")
        elif before["status"] == after["status"] == "PASS":
            control[meta["split"], meta["category"]].append((qid, after["question_ru"], first))
        for mode in ("A3", "A4"):
            row = archive.translations[qid, mode]
            if row["retry_count"]:
                add(qid, row["question_ru"], row["attempts"][-1]["raw_translation"], "after_retry")
    for _, group in sorted(control.items()):
        used = set()
        for qid, question, text in sorted(group, key=lambda x: digest([20261217, *x])):
            key = candidate_id(question, text)
            if key not in used and key not in packets_by_split[archive.meta[qid]["split"]]:
                add(qid, question, text, "stratified_control")
                used.add(key)
            if len(used) == control_per_stratum:
                break
    counts = {
        split: dict(total=len(rows), **Counter(reason for key in rows for reason in reasons[split, key]))
        for split, rows in packets_by_split.items()
    }
    return {split: [rows[key] for key in sorted(rows)] for split, rows in packets_by_split.items()}, counts


def load_labels(paths, materials):
    allowed = {row["candidate_id"]: row for group in materials.values() for row in group}
    out = {}
    for path in paths:
        for row in read_csv(path):
            key = row["candidate_id"]
            original = allowed.get(key)
            if (set(row) != set(FIELDS) or original is None
                    or any(row[k] != original[k] for k in FIELDS[:4])):
                raise ValueError(f"Метка не соответствует слепому пакету: {key}")
            label = row["label"].strip().upper()
            if label:
                if label not in ("ACCEPTABLE", "UNACCEPTABLE", "UNSURE") or key in out:
                    raise ValueError(f"Недопустимая или повторная метка: {key}")
                out[key] = label
    return out


def audit(archive):
    transitions = Counter()
    per_rule = defaultdict(list)
    overlap = Counter()
    for qid, meta in archive.meta.items():
        v1, v2, retry = (archive.translations[qid, m] for m in ("A0", "A1", "A3"))
        final = v2["attempts"][0]
        rules = {r["rule"] for r in final["validation"]["issues"]}
        text = final["raw_translation"].strip()
        evaluated = [archive.search.get(key_for(qid, text, p)) for p in archive.profiles]
        are = mean(row["all_required_evidence"] for row in evaluated) if all(evaluated) else None
        hybrid = next((row["all_required_evidence"] for profile, row in zip(archive.profiles, evaluated, strict=True)
                       if profile.method == "hybrid_graph" and row is not None), None)
        for split, hop in sets_for(meta):
            transitions[split, hop, "V1_TO_V2", v1["status"], v2["status"]] += 1
            if retry["retry_count"]:
                transitions[split, hop, "V2_TO_RETRY", v2["status"], retry["status"]] += 1
            for rule in rules:
                per_rule[split, hop, rule].append((v1["status"], v2["status"], len(rules) - 1, are, hybrid))
            for left, right in combinations(sorted(rules), 2):
                overlap[split, hop, left, right] += 1
    t = [dict(split=s, hop=h, comparison=name, before=x, after=y, n=n)
         for (s, h, name, x, y), n in sorted(transitions.items())]
    o = [dict(split=s, hop=h, rule=x, co_rule=y, n=n) for (s, h, x, y), n in sorted(overlap.items())]
    frequencies = []
    for split, hop in sorted({key[:2] for key in transitions}):
        for rule in sorted(set(RULES) | {k[2] for k in per_rule}):
            records = per_rule[split, hop, rule]
            counts = Counter(x[1] for x in records)
            observed = [a for _, _, _, a, _ in records if a is not None]
            hybrid = [hg for _, _, _, _, hg in records if hg is not None]
            frequencies.append(dict(
                split=split, hop=hop, rule=rule, fired=len(records), historically_blocked=counts["REVIEW"] + counts["FAIL"],
                v1_pass=sum(x[0] == "PASS" for x in records), pass_count=counts["PASS"], review=counts["REVIEW"],
                fail=counts["FAIL"], with_co_rule=sum(x[2] > 0 for x in records),
                co_rule_occurrences=sum(x[2] for x in records), historical_exact_text_n=len(observed),
                historical_exact_text_mean_are=mean(observed) if observed else None,
                historical_exact_text_hybrid_graph_n=len(hybrid),
                historical_exact_text_hybrid_graph_are=mean(hybrid) if hybrid else None,
            ))
    return t, frequencies, o


def write_audit(folder, archive):
    t, f, o = audit(archive)
    materials, counts = packets(archive)
    for split, rows in materials.items():
        path = folder / f"expert_review_{split.lower()}.csv"
        # Повторный аудит сохраняет уже полученную ручную разметку.
        if not path.exists():
            write_csv(path, rows, FIELDS)
    write_csv(folder / "transitions.csv", t)
    write_csv(folder / "rule_frequencies.csv", f)
    write_csv(folder / "rule_cooccurrence.csv", o)
    save_json(folder / "summary.json", dict(status="ARCHIVE AUDIT", expert_packet=counts, source=archive.provenance))
    return counts
