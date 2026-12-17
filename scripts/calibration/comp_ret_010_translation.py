"""Подсказки Tencent, неизменяемые ответы и управляемые повторы."""

from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
import re
from time import perf_counter

from calibration import hymt3_local as local
from calibration.comp_ret_010_protocol import ROOT, plain, read_csv
from calibration.comp_ret_010_validator import CYRILLIC, normalize, term_pattern
from calibration.ofat_plan import digest


HEADER = "Reference the following translations:\n"
DIRECTIVE = ("Translate the following text into English. Note that you must ONLY output the translated result "
             "without any additional explanation:\n\n")
TEMPLATE_SHA256 = digest([HEADER, DIRECTIVE, "{source} translates to {target}\n"])
ORIGINS = {"curated", "mapping", "kg_entity", "shared_concept"}
FIELDS = {"source", "target", "confidence", "origin"}
EXPORT_FIELDS = FIELDS | {"source_revision", "reviewed_by", "reference"}
NEGATION_HINTS = {
    "не": "not", "без": "without", "нет": "no", "никогда": "never",
    "неаннотированных": "unannotated",
}


def hint_line(pair):
    source, target = pair
    return f"{source} translates to {target}\n"


def clean_hint(value):
    return (isinstance(value, str) and 0 < len(value) <= 140 and value == value.strip()
            and all(ch.isprintable() for ch in value) and "<" not in value and ">" not in value
            and not re.search(r"(?i)\btranslates\s+to\b", value))


class Terminology:
    def __init__(self, config, abbreviations, root=ROOT):
        self.limit = config["max_hints"]
        self.characters = config["max_context_chars"]
        cutoff = config["min_confidence"]
        if not (type(self.limit) is int and 0 <= self.limit <= 12 and type(self.characters) is int
                and 0 <= self.characters <= 1000 and 0 <= cutoff <= 1):
            raise ValueError("Недопустимый бюджет терминологии")
        rows = list(config["mappings"])
        if any(set(row) != FIELDS or row["origin"] != "curated" for row in rows):
            raise ValueError("Неверная схема встроенного словаря")
        for export in config["exports"]:
            if (set(export) != {"path", "sha256", "origins"} or not export["origins"]
                    or not set(export["origins"]) <= ORIGINS - {"curated"}):
                raise ValueError("Неизвестный тип экспорта терминологии")
            path = (root / export["path"]).resolve()
            forbidden = {"reports", "questions", "holdout", "gold", "evaluation", "benchmark", "answers", "evidence"}
            relative = path.relative_to(root.resolve())
            if (not relative.is_relative_to("config/terminology")
                    or forbidden & set(re.findall(r"[a-z]+", relative.as_posix().lower()))
                    or sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != export["sha256"]):
                raise ValueError(f"Недопустимый экспорт терминологии: {path}")
            entries = read_csv(path)
            if not entries or any(set(row) != EXPORT_FIELDS or row["origin"] not in export["origins"]
                   or not all(row[key].strip() for key in EXPORT_FIELDS - FIELDS) for row in entries):
                raise ValueError(f"Требуется проверенный двуязычный экспорт: {path}")
            rows.extend(entries)
        candidates = defaultdict(set)
        for family in abbreviations:
            for source in family["ru"]:
                if CYRILLIC.search(source):
                    candidates[normalize(source).casefold()].add(family["en"][0])
        for row in rows:
            source, target = row["source"], row["target"]
            score = float(row["confidence"])
            if not (clean_hint(source) and clean_hint(target) and CYRILLIC.search(source)
                    and not CYRILLIC.search(target) and 0 <= score <= 1 and isfinite(score)):
                raise ValueError("Недопустимая запись терминологии")
            if score >= cutoff:
                candidates[normalize(source).casefold()].add(target)
        self.ambiguous = {source for source, targets in candidates.items() if len(targets) > 1}
        self.patterns = [(re.compile(term_pattern(source), re.I), next(iter(targets)))
                         for source, targets in sorted(candidates.items()) if source not in self.ambiguous]

    def select(self, question):
        source = normalize(question)
        matches = [(m.start(), m.end(), m.group(), target) for pattern, target in self.patterns
                   for m in pattern.finditer(source)]
        chosen, spans = [], []
        for start, end, raw, target in sorted(matches, key=lambda match: (-(match[1] - match[0]), match)):
            if not any(start < high and end > low for low, high in spans):
                spans.append((start, end))
                chosen.append((raw, target))
        return self.bound(chosen)

    def bound(self, hints):
        candidates = defaultdict(set)
        for source, target in hints:
            candidates[source.casefold()].add(target)
        selected = []
        remaining = self.characters - len(HEADER) - 1
        for source, target in dict.fromkeys(map(tuple, hints)):
            size = len(hint_line((source, target)))
            if (len(selected) < self.limit and size <= remaining and len(candidates[source.casefold()]) == 1
                    and source.casefold() not in self.ambiguous and clean_hint(source) and clean_hint(target)
                    and (source, target) not in selected):
                selected.append((source, target))
                remaining -= size
        return selected


def prompt(question, hints, *, format_retry=False):
    if hints:
        return HEADER + "".join(map(hint_line, hints)) + "\n" + DIRECTIVE + question
    return DIRECTIVE + question if format_retry else plain(question)


def request_key(model, transport, content):
    return digest(["comp-ret-010-raw-v1", model, transport, content])


def decision_key(raw_key, strategy, validator_hash, retry):
    return digest(["comp-ret-010-decision-v1", raw_key, strategy, validator_hash, retry])


def raw_request(client, content):
    start = perf_counter()
    response = client.post("/v1/chat/completions",
                           json=dict(messages=[dict(role="user", content=content)], **local.GENERATION))
    response.raise_for_status()
    elapsed = perf_counter() - start
    try:
        payload = response.json()
        choice, = payload["choices"]
        text, finish = choice["message"]["content"], choice["finish_reason"]
        if finish not in ("stop", "length") or not isinstance(text, str):
            raise ValueError("Неизвестный формат ответа")
        usage, timings = payload.get("usage", {}), payload.get("timings", {})
        return dict(raw_translation=text, finish_reason=finish, api_seconds=elapsed,
                    input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                    generation_tokens_per_second=timings.get("predicted_per_second"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Некорректный протокол ответа llama-server") from error


def retry_prompt(question, result, baseline_hints, terminology):
    source = normalize(question)
    issues = result["issues"]
    specifics = [tuple(hint) for row in issues for hint in row["hints"]
                 if re.search(term_pattern(hint[0]), source)]
    specifics.extend((token, NEGATION_HINTS[token.lower()]) for row in issues if row["rule"] == "NEGATION"
                     for token in row["source"] if token.lower() in NEGATION_HINTS)
    format_retry = any(row["rule"] == "OUTPUT_FORMAT" for row in issues)
    # Без соответствующего изменения промпта повтор с тем же seed бесполезен.
    if not specifics and not format_retry:
        return None
    hints = terminology.bound(specifics + list(baseline_hints))
    return prompt(question, hints, format_retry=format_retry), hints


def total_field(attempts, name):
    data = [attempt[name] for attempt in attempts]
    return sum(data) if all(value is not None for value in data) else None


def candidate_record(raw, result):
    return dict(raw, validation=result)


def run_translation(question, hints, validator, terminology, retries, get_raw):
    initial = prompt(question, hints)
    content = initial
    attempts, used = [], set()
    reasons = []
    for _ in range(1 + retries):
        raw = get_raw(content)
        check = validator.validate(question, raw["raw_translation"], finish=raw["finish_reason"])
        attempts.append(candidate_record(raw, check))
        used.add(content)
        if check["status"] == "PASS" or len(attempts) > retries:
            break
        next_attempt = retry_prompt(question, check, hints, terminology)
        if next_attempt is None or next_attempt[0] in used:
            break
        content, _ = next_attempt
        reasons.append([issue["rule"] for issue in check["issues"]])
    final = attempts[-1]
    return dict(validator=validator.version, status=final["validation"]["status"], attempts=attempts,
                translated_en=final["raw_translation"].strip() if final["validation"]["status"] == "PASS" else None,
                retry_count=len(attempts) - 1, retry_reasons=reasons, initial_hints=hints,
                terminology_context_chars=len(initial) - len(DIRECTIVE + question) if hints else 0,
                api_seconds=total_field(attempts, "api_seconds"),
                input_tokens=total_field(attempts, "input_tokens"), output_tokens=total_field(attempts, "output_tokens"),
                extra_input_tokens=total_field(attempts[1:], "input_tokens"),
                extra_output_tokens=total_field(attempts[1:], "output_tokens"),
                generation_sources=dict(Counter(a["source"] for a in attempts)))
