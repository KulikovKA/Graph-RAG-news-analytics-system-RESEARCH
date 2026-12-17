"""Политики допуска и ограниченный контроль исправлений V2.1."""

import re

from calibration.comp_ret_010_protocol import plain
from calibration.comp_ret_010_translation import retry_prompt
from calibration.comp_ret_010_validator import SUPERSCRIPT, Validator, erase, normalize, value
from calibration.ofat_plan import digest


VERSION = "comp-ret-010b-admission-v1"
POLICIES = {
    "P0": ("V1", False, ()),
    "P1": ("V2", False, ()),
    "P2": ("V2", True, ()),
    "P3": ("V2", True, ("FAIL",)),
    "P4": ("V1+V2", False, ()),
    "P5": ("V2", True, ("REVIEW", "FAIL")),
    "P6": ("V1+V2.1", False, ()),
}
ALLOWED = frozenset(("ALLOW", "ALLOW_WITH_WARNINGS"))
RANK = {"FAIL": 0, "REVIEW": 1, "PASS": 2}


def admission(policy, outcome, *, v1=None, correction=None, attempted=False):
    family, allow_review, retry = POLICIES[policy]
    status = outcome["status"]
    if status not in RANK or (family.startswith("V1") and v1 not in ("PASS", "FAIL")):
        raise ValueError(f"Недопустимый статус для {policy}")
    if family.startswith("V1"):
        if v1 == "FAIL":
            action, reason = "BLOCK", "V1_REJECTED"
        elif "+" in family and status != "PASS":
            action, reason = "ALLOW_WITH_WARNINGS", "V1_ACCEPTED_DIAGNOSTIC_WARNING"
        else:
            action, reason = "ALLOW", "V1_ACCEPTED"
    elif status in retry and correction is not None and not attempted:
        action, reason = "RETRY", "REPAIR_PROMPT_AVAILABLE"
    elif status == "PASS":
        action, reason = "ALLOW", "VALIDATOR_PASS"
    elif status == "REVIEW" and allow_review:
        action, reason = "ALLOW_WITH_WARNINGS", "POLICY_ADMITS_REVIEW"
    else:
        action, reason = "BLOCK", "POLICY_BLOCKS_" + status
    return dict(action=action, reason=reason, policy=policy, policy_version=VERSION,
                rules=[rule["rule"] for rule in outcome["issues"]])


def choose(initial, retry):
    if retry is not None and RANK[retry["validation"]["status"]] > RANK[initial["validation"]["status"]]:
        return retry
    return initial


def correction(question, first, terms):
    if first["validation"]["status"] == "PASS":
        return None
    repaired = retry_prompt(question, first["validation"], (), terms)
    if repaired is None or repaired[0] == plain(question):
        return None
    return repaired[0]


CO_PREFIX = re.compile(r"(?<!\w)co-(?=[a-z])")
SCIENTIFIC_SUFFIX = re.compile(r"(?:\.\d+|[+⁺⁻](?!\w))")
WORD_FORMS = re.compile(r"\b(?:тремя\b|двух(?=этапн)|\d+-дневн[а-яё]*\b|днями\b)", re.I)
SENTENCES = re.compile(r"[.!?]+(?=\s|$)")
RSN = re.compile(r"\bблагодаря тому,? что\b", re.I)
V21_CHANGES = ("co-prefix", "scientific-suffix", "source-cardinal-and-day-inflection",
               "matching-sentence-structure", "explicit-causal-clause")


def numeric_alias(match):
    text = match.group().casefold()
    if text[0].isdigit():
        return text.split("-", 1)[0] + " дней"
    return {"тремя": "3", "двух": "2-", "днями": "дня"}[text]


class ValidatorV21(Validator):
    def __init__(self, config):
        super().__init__(config)
        self.version = "V2.1.0"
        self.identity = digest([config, self.version, V21_CHANGES])

    def symbols(self, text, lang, borrowed=()):
        detected = super().symbols(CO_PREFIX.sub("   ", text), lang, borrowed)
        exact = []
        for token, raw, (start, end) in detected:
            suffix = SCIENTIFIC_SUFFIX.match(text, end) if token[-1:].isdigit() else None
            if suffix is not None:
                token += suffix.group().translate(SUPERSCRIPT)
                raw, end = text[start:suffix.end()], suffix.end()
            exact.append((token, raw, (start, end)))
        return exact

    def extract(self, text, lang, borrowed=()):
        if lang != "ru" or not WORD_FORMS.search(text):
            return super().extract(text, lang, borrowed)
        symbols = self.symbols(text, lang, borrowed)
        residue = erase(text, [span for _, _, span in symbols])
        offsets = [(i, i + 1) for i in range(len(text))]
        # Сохраняем позиции исходных идентификаторов и журналируем исходные формы чисел.
        for match in reversed(list(WORD_FORMS.finditer(residue))):
            start, end = match.span()
            normalized = numeric_alias(match)
            offsets[start:end] = [match.span()] * len(normalized)
            residue = residue[:start] + normalized + residue[end:]
        quantities = []
        for match in self.quantities[lang].finditer(residue):
            first, second, unit, operator = match.group("first", "second", "unit", "operator")
            numbers = (value(first, lang), value(second, lang)) if second else (value(first, lang),)
            op = self.operators.get((operator or "").lower(), "")
            start, end = match.span()
            fragment = text[offsets[start][0]:offsets[end - 1][1]].strip()
            quantities.append(((op, *numbers), self.units.get(unit, ""), fragment))
        return symbols, quantities

    def validate(self, source, candidate, *, finish="stop", similarity=None):
        result = super().validate(source, candidate, finish=finish, similarity=similarity)
        if not isinstance(candidate, str) or not candidate.strip():
            return result
        left, right = normalize(source), normalize(candidate)
        corrected = set()
        if len(SENTENCES.findall(left)) == len(SENTENCES.findall(right)) and left.count("?") == right.count("?"):
            corrected.add("EXTRA_SENTENCE")
        if len(RSN.findall(left)) == len(re.findall(r"\bbecause\b", right, re.I)) == 1:
            corrected.add("ADDED_EXPLANATION")
        issues = [issue for issue in result["issues"] if issue["rule"] not in corrected]
        return self.result(issues, result["checks"], similarity)
