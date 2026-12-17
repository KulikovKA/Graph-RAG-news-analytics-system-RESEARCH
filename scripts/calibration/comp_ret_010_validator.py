"""Проверка наблюдаемых ограничений научного перевода."""

from collections import Counter
from decimal import Decimal, DecimalException, localcontext
import re
import unicodedata

from calibration.hymt3_local import SPECIAL
from calibration.ofat_plan import digest


DASH = str.maketrans("‐‑‒–—−", "------")
SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SUPERSCRIPT = str.maketrans("⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "+-0123456789")
CYRILLIC = re.compile(r"[А-Яа-яЁё]")
SYMBOL = re.compile(
    r"(?<!\w)(?:10\.\d{4,9}/[\w.()/:-]+|(?:PMC|PMID|NCT|rs)\d+|"
    r"[A-Fa-f0-9]{8}(?:-[A-Fa-f0-9]{4}){3}-[A-Fa-f0-9]{12}|"
    r"[A-Za-z]+(?:\d|[₀-₉])[\w]*(?:[.-][A-Za-z0-9]+)*|"
    r"[A-Z]{2,}(?:-[A-Z0-9]+)*|[A-Za-z]+[A-Z][A-Za-z0-9]+|"
    r"(?:[A-Z][a-z]?[0-9₀-₉]*){2,}|[A-Za-zΑ-ω][\w]*(?:\s*[=^]\s*[\w.+-]+)+)(?!\w)"
)
NUMBER = (r"[+-]?(?:\d{1,3}(?: \d{3})+(?!\d)|\d+(?:[.,]\d+)?)"
          r"(?:[eE][+-]?\d+|\s*[×x]\s*10(?:[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\^[+-]?\d+))?")
CARDINALS = {
    "ru": ("ноль", None, "два|две|двух", "три|трёх|трех", "четыре|четырёх|четырех", "пять|пяти",
           "шесть|шести", "семь|семи", "восемь|восьми", "девять|девяти", "десять|десяти",
           "одиннадцать|одиннадцати", "двенадцать|двенадцати", "тринадцать|тринадцати",
           "четырнадцать|четырнадцати", "пятнадцать|пятнадцати", "шестнадцать|шестнадцати",
           "семнадцать|семнадцати", "восемнадцать|восемнадцати", "девятнадцать|девятнадцати", "двадцать|двадцати"),
    "en": ("zero", None, "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
           "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"),
}
CARDINAL_VALUES = {lang: {word: str(n) for n, forms in enumerate(names) if forms for word in forms.split("|")}
                   for lang, names in CARDINALS.items()}
COMPARATORS = {
    ">": (">", "more than", "greater than", "более", "больше"),
    "<": ("<", "less than", "менее", "меньше"),
    ">=": (">=", "≥", "at least", "не менее"),
    "<=": ("<=", "≤", "at most", "не более"),
}
NEG = {
    "ru": re.compile(r"\b(?:не(?! (?:только|менее|более)\b)|нет|без|никогда|никак(?:ой|их)|"
                     r"отсутств\w+|неаннотирован\w+)\b", re.I),
    "en": re.compile(r"\b(?:not(?! only\b)|no|never|without|neither|nor|cannot|absen(?:ce|t)|"
                     r"unannotated)\b|(?<=\w)n['’]t\b", re.I),
}
DIRECTION = {
    "change": {
        "up": (r"увелич\w*|повыш\w*|рост\w*|возраст\w*", r"increas\w*|ris(?:e|es|ing)|rose"),
        "down": (r"уменьш\w*|сни[жз]\w*|паден\w*", r"decreas\w*|declin\w*|fall(?:s|ing)?"),
    },
    "activity": {
        "up": (r"активац\w*|активир\w*", r"activat\w*"),
        "down": (r"ингибир\w*|ингибиц\w*|подавлен\w*", r"inhibit\w*|suppress\w*"),
    },
}
WORD = r"[A-Za-z][A-Za-z0-9-]*"
CAUSAL = {
    "ru": (
        (re.compile(rf"\b({WORD})\s+(?:вызывает|вызвал|приводит к)\s+({WORD})\b"), False),
        (re.compile(rf"(?i:\b(?:вызывает|вызвал)\s+ли)\s+({WORD})\s+({WORD})\b"), False),
    ),
    "en": (
        (re.compile(rf"\b({WORD})\s+(?:causes?|caused|leads? to)\s+({WORD})\b"), False),
        (re.compile(rf"\b({WORD})\s+(?:is|was) caused by\s+({WORD})\b"), True),
    ),
}


def normalize(text):
    text = unicodedata.normalize("NFC", text).translate(DASH)
    text = "".join(unicodedata.normalize("NFKC", ch) if "\uff01" <= ch <= "\uff5e" else ch for ch in text)
    return " ".join(text.split())


def term_pattern(value):
    return r"(?<!\w)" + re.escape(normalize(value)) + r"(?!\w)"


def erase(text, spans):
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + " " * (end - start) + text[end:]
    return text


def value(number, language):
    if number.lower() in CARDINAL_VALUES[language]:
        return CARDINAL_VALUES[language][number.lower()]
    if language == "en" and re.fullmatch(r"[+-]?[1-9]\d{0,2},\d{3}", number):
        number = number.replace(",", "")
    number = re.sub(r"\s*[×x]\s*10\^?", "e", number.translate(SUPERSCRIPT))
    try:
        parsed = Decimal(number.replace(" ", "").replace(",", "."))
    except DecimalException:
        return "unparsed:" + number
    if not parsed:
        return "0"
    with localcontext() as ctx:
        ctx.prec = max(28, len(parsed.as_tuple().digits))
        compact = parsed.normalize(context=ctx) if abs(parsed.adjusted()) <= 999999 else parsed
    return format(compact, "f") if abs(compact.adjusted()) <= 30 else str(compact)


class Validator:
    def __init__(self, config):
        self.config = config
        self.identity = digest(config)
        self.version = config["version"]
        self.units = {}
        for canonical, aliases in config["units"].items():
            for alias in (canonical, *aliases):
                if alias in self.units and self.units[alias] != canonical:
                    raise ValueError(f"Неоднозначная единица: {alias}")
                self.units[alias] = canonical
        unit = "|".join(re.escape(s) for s in sorted(self.units, key=lambda s: (-len(s), s)))
        self.operators = {alias: key for key, aliases in COMPARATORS.items() for alias in aliases}
        operators = "|".join(re.escape(s) for s in sorted(self.operators, key=lambda s: (-len(s), s)))
        # Знак диапазона отделён от знака самого числа, единица может быть общей для двух концов.
        self.quantities = {}
        for language, words in CARDINAL_VALUES.items():
            number = rf"(?:{NUMBER}|(?i:\b(?:{'|'.join(words)})\b))"
            self.quantities[language] = re.compile(
                rf"(?<![\w.])(?:(?P<operator>(?i:{operators}))\s*)?(?P<first>{number})"
                rf"(?:\s*(?:-|\b(?:to|до)\b)\s*(?P<second>{number}))?"
                rf"(?:[ -]?(?P<unit>{unit})(?!\w))?(?![\w]|[.,]\d)"
            )
        self.aliases = {lang: {} for lang in ("ru", "en")}
        for family in config["abbreviations"]:
            canonical = family["en"][0]
            for lang in self.aliases:
                for alias in family[lang]:
                    normalized = normalize(alias)
                    key = normalized.casefold() if " " in alias else normalized
                    if key in self.aliases[lang] and self.aliases[lang][key] != canonical:
                        raise ValueError(f"Неоднозначная аббревиатура: {alias}")
                    self.aliases[lang][key] = canonical

    def symbols(self, text, lang, borrowed=()):
        found, spans = [], []
        aliases = self.aliases[lang]
        for token in sorted(aliases, key=lambda s: (-len(s), s)):
            for match in re.finditer(term_pattern(token), text, flags=re.I if " " in token else 0):
                found.append((aliases[token], match.group(), match.span()))
            text = erase(text, [span for _, _, span in found])
        for token in sorted(set(self.config["case_sensitive_terms"]) | set(borrowed), key=lambda s: (-len(s), s)):
            for match in re.finditer(term_pattern(token), text, flags=re.I):
                if match.span() not in spans:
                    found.append((match.group(), match.group(), match.span()))
                    spans.append(match.span())
            text = erase(text, spans)
        for match in SYMBOL.finditer(text):
            token = match.group()
            if self.quantities[lang].fullmatch(token):
                continue
            charge = re.match(r"[+\-⁺⁻](?!\w)", text[match.end():]) if re.search(r"[0-9₀-₉]$", token) else None
            span = match.span() if charge is None else (match.start(), match.end() + 1)
            raw = text[slice(*span)]
            canonical = re.sub(r"\s+", "", raw.translate(SUBSCRIPT).translate(SUPERSCRIPT))
            found.append((canonical, raw, span))
        return sorted(found, key=lambda item: item[2])

    def extract(self, text, lang, borrowed=()):
        symbols = self.symbols(text, lang, borrowed)
        rest = erase(text, [span for _, _, span in symbols])
        quantity = []
        for m in self.quantities[lang].finditer(rest):
            first, second, unit, operator = m.group("first", "second", "unit", "operator")
            numbers = (value(first, lang), value(second, lang)) if second else (value(first, lang),)
            unit = self.units.get(unit, "")
            operator = self.operators.get((operator or "").lower(), "")
            quantity.append(((operator, *numbers), unit, m.group().strip()))
        return symbols, quantity

    def validate(self, source, candidate, *, finish="stop", similarity=None):
        issues = []
        a = normalize(source)
        b = normalize(candidate) if isinstance(candidate, str) else ""
        checks = {}

        def issue(rule, severity, left, right, hints=()):
            issues.append(dict(rule=rule, severity=severity, source=list(left), target=list(right),
                               hints=[list(pair) for pair in hints]))

        if (finish != "stop" or not b or len(b) > self.config["max_chars"] or not b.endswith("?")
                or "\n" in (candidate or "") or "\r" in (candidate or "")
                or SPECIAL.search(b) or re.match(r"(?i)^(?:english )?translation\s*:|^```", b)):
            issue("OUTPUT_FORMAT", "critical", (source,), (b,))
        if not b:
            return self.result(issues, checks, similarity)

        left, aq = self.extract(a, "ru")
        right, bq = self.extract(b, "en", [term for term, _, _ in left if term not in self.aliases["en"].values()])
        lt, rt = (Counter(k for k, _, _ in entries) for entries in (left, right))
        checks["terminology"] = (lt == rt) if lt or rt else None
        if lt != rt:
            missing, added = lt - rt, rt - lt
            hints = [(raw, term) for term, raw, _ in left if term in missing]
            issue("SCIENTIFIC_TERM", "critical", (raw for term, raw, _ in left if term in missing),
                  (raw for term, raw, _ in right if term in added), hints)
        residue = erase(b, [span for _, _, span in right])
        if CYRILLIC.search(residue) or any(CYRILLIC.search(raw) for _, raw, _ in right):
            issue("OFF_TARGET_LANGUAGE", "critical", (), CYRILLIC.findall(b))

        av, bv = (Counter(nums for nums, _, _ in entries) for entries in (aq, bq))
        au, bu = (Counter((nums, unit) for nums, unit, _ in entries) for entries in (aq, bq))
        checks["numeric"] = (au == bu) if au or bu else None
        if au != bu:
            rule = "NUMERIC_VALUE_OR_RANGE" if av != bv else "UNIT_OR_PERCENT"
            hints = [(raw, op + "-".join(nums) + (" " + unit if unit else ""))
                     for (op, *nums), unit, raw in aq]
            issue(rule, "critical", (raw for _, _, raw in aq), (raw for _, _, raw in bq), hints)

        neg_a = NEG["ru"].findall(a) + NEG["en"].findall(a)
        neg_b = NEG["en"].findall(b)
        if len(neg_a) != len(neg_b):
            issue("NEGATION", "critical" if bool(neg_a) != bool(neg_b) else "review", neg_a, neg_b)
        elif len(neg_a) > 1:
            issue("NEGATION_SCOPE", "review", neg_a, neg_b)
        if len(neg_a) == len(neg_b) == 1:
            ignored = {"ru": set(), "en": set()}
            for language, text, entries, marker in (("ru", a, left, "без"), ("en", b, right, "without")):
                ignored[language] = {term for term, _, (start, _) in entries
                                     if re.search(rf"\b{marker}\s+$", text[:start], re.I)}
            if ignored["ru"] and ignored["en"] and ignored["ru"] != ignored["en"]:
                issue("NEGATION_ATTACHMENT", "critical", sorted(ignored["ru"]), sorted(ignored["en"]))

        for family, directions in DIRECTION.items():
            polarity = [{direction: re.findall(r"\b(?:" + expressions[i] + r")\b", text, re.I)
                         for direction, expressions in directions.items()} for i, text in enumerate((a, b))]
            present = [set(d for d, matches in group.items() if matches) for group in polarity]
            if present[0] != present[1]:
                fragments = [[m for matches in group.values() for m in matches] for group in polarity]
                reversed_direction = all(len(group) == 1 for group in present)
                english = {("change", "up"): "increase", ("change", "down"): "decrease",
                           ("activity", "up"): "activate", ("activity", "down"): "inhibit"}
                hints = [(token, english[family, direction]) for direction in present[0]
                         for token in polarity[0][direction]] if len(present[0]) == 1 else []
                issue(f"DIRECTION_{family.upper()}", "critical" if reversed_direction else "review", *fragments, hints)

        relations = []
        for lang, text, symbols in (("ru", a, lt), ("en", b, rt)):
            relations.append({(y, x) if reverse else (x, y)
                              for pattern, reverse in CAUSAL[lang] for x, y in pattern.findall(text)
                              if x != y and x in symbols and y in symbols})
        if len(relations[0]) == len(relations[1]) == 1:
            (x, y), = relations[0]
            if relations[1] == {(y, x)}:
                issue("CAUSAL_ENDPOINTS", "critical", (x, y), (y, x))
        if b.count("?") > a.count("?") or re.search(r"\?\s*\S", b) or re.search(r"[.!]\s+[A-Z][a-z]", b):
            issue("EXTRA_SENTENCE", "review", (a,), (b,))
        if re.search(r"\bbecause\b", b, re.I) and not re.search(r"\b(?:потому что|поскольку|так как|ибо|because)\b", a, re.I):
            issue("ADDED_EXPLANATION", "review", (a,), (b,))
        return self.result(issues, checks, similarity)

    def result(self, issues, checks, similarity):
        critical = any(item["severity"] == "critical" for item in issues)
        status = "FAIL" if critical else "REVIEW" if issues else "PASS"
        return dict(status=status, issues=issues, checks=checks, semantic_similarity=similarity,
                    reason="; ".join(item["rule"] for item in issues) if issues else "observed_constraints_preserved",
                    validator_version=self.version, validator_config_sha256=self.identity)
