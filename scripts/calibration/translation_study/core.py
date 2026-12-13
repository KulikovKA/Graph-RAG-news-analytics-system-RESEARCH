"""Контракты корпуса, адаптер промышленного Marian и формальные метрики."""

from collections import Counter
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from calibration.interactions.cache import file_hash
from calibration.ofat_plan import digest


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "reports/ragas/corpus200-hop-extension-ru-v1"
LOCK = ROOT / "config/comp_ret_007_translator.json"
MAIN = ROOT.parent / "Graph-based RAG for article analysis"
OUTPUT = ROOT / "artifacts/comparison/COMP-RET-007-TRANSLATION"
ENGLISH_SHA = "a53716856b7560818501a0b913ea204e6aed6068651c8bd7f7335246cbe3f6d0"
COUNTS = {"single_hop_specific": 60, "multi_hop_specific": 120, "multi_hop_abstract": 120}
BEAMS = (1, 2, 4, 8)
CONTROL = 4
EN = "EN_ORIGINAL"
RU = "RU_DIRECT"
MT = "RU_TRANSLATED"
ERROR_TYPES = ("entity_loss", "entity_substitution", "relation_loss", "negation_change", "number_change",
               "constraint_loss", "temporal_or_causal_change", "logical_step_loss", "incomplete", "hallucination")


def jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def dataset(source, directory=DATA):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if (manifest["english_source_sha256"] != ENGLISH_SHA or file_hash(source) != ENGLISH_SHA
            or manifest["questions"] != 300 or manifest["category_counts"] != COUNTS
            or manifest["independent_holdout"] is not False):
        raise ValueError("Исходный снимок вопросов не совпадает с закреплённым")
    for name in ("questions_ru.jsonl", "translation_review.csv"):
        if file_hash(directory / name) != manifest["files_sha256"][name]:
            raise ValueError(f"Хеш русского датасета не совпадает: {name}")
    english, russian = jsonl(source), jsonl(directory / "questions_ru.jsonl")
    fields = {"question_id", "question_en", "question_ru", "question_type", "source_question_sha256",
              "translation_status", "translation_provenance"}
    for before, after in zip(english, russian, strict=True):
        if (set(after) != fields or before["question_id"] != after["question_id"]
                or before["question_type"] != after["question_type"] or before["question"] != after["question_en"]
                or sha256(before["question"].encode()).hexdigest() != after["source_question_sha256"]
                or not re.search("[А-Яа-яЁё]", after["question_ru"]) or not after["question_ru"].endswith("?")
                or after["translation_status"] != "agent_reviewed"
                or after["translation_provenance"] != "manual_primary_agent_from_english_question_only"):
            raise ValueError(f"Неверная или нерецензированная пара {before['question_id']}")
    if len({x["question_id"] for x in russian}) != 300 or Counter(x["question_type"] for x in russian) != COUNTS:
        raise ValueError("Неверный состав русских вопросов")
    return russian, manifest


def beam_mode(beam):
    return MT if beam == CONTROL else f"RU_TRANSLATED_BEAMS_{beam}"


def experiment_spec(name):
    if name == "EXP-16":
        return dict(modes=(EN, RU, MT), beams=(CONTROL,), translation_requests=300, observations=5400, reference_rows=0)
    if name == "EXP-17":
        return dict(modes=(EN, *(beam_mode(beam) for beam in BEAMS)), beams=BEAMS,
                    translation_requests=1200, observations=7200, reference_rows=1800)
    raise ValueError(f"Неизвестный эксперимент {name}")


def model_path(main, parameter):
    if parameter is not None:
        return parameter.resolve()
    value = os.getenv("TRANSLATION_MODEL_PATH")
    if not value and (main / ".env").is_file():
        for line in (main / ".env").read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("TRANSLATION_MODEL_PATH="):
                value = line.split("=", 1)[1].strip().strip("\"'")
                break
    if not value:
        raise ValueError("Укажите фактически установленную MarianMT через --model")
    path = Path(value)
    return (path if path.is_absolute() else main / path).resolve()


def model_lock(main, model):
    lock = json.loads(LOCK.read_bytes())
    source = main / lock["translation_module"]
    if sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != lock["translation_module_sha256_lf"]:
        raise ValueError("Код MAIN TranslationService отличается от закреплённого")
    # Не допускаем артефакты, которые AutoModel мог бы предпочесть закреплённому файлу.
    present = {path.name for path in model.iterdir() if path.is_file()}
    if present - set(lock["files_sha256"]) - {".gitattributes", "README.md"}:
        raise ValueError("В каталоге MarianMT есть незакреплённые файлы")
    for name, checksum in lock["files_sha256"].items():
        if file_hash(model / name) != checksum:
            raise ValueError(f"Отличается файл MarianMT: {name}")
    return lock, source


def translation_key(text, beam, model_identity):
    return digest([text, "ru-en", model_identity, 512, 512, beam, False, True, 1])


def load_main(source):
    spec = importlib.util.spec_from_file_location("_comp_ret_007_main_translation", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TranslationStudy:
    def __init__(self, module, model, identity):
        self.module, self.identity = module, identity
        self.provider = module.MarianTranslationProvider(str(model), 512, 512, CONTROL)
        self.loading_seconds = None
        self.service = module.TranslationService(self, identity=identity)
        self.language, self.valid = module.detect_language, module._valid
        module.detect_language = self.measure_language
        module._valid = self.measure_validation

    def close(self):
        self.module.detect_language = self.language
        self.module._valid = self.valid
        self.provider._model = None
        self.provider._tokenizer = None

    def warm_models(self):
        if self.loading_seconds is not None:
            return
        start = perf_counter()
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        model = AutoModelForSeq2SeqLM.from_pretrained(self.provider.path, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(self.provider.path, local_files_only=True)
        self.provider._model = model.to("cpu").eval()
        self.provider._tokenizer = tokenizer
        self.loading_seconds = perf_counter() - start

    def measure_language(self, text):
        start = perf_counter()
        self.detected = self.language(text)
        self.detection += perf_counter() - start
        return self.detected

    def measure_validation(self, text, translated):
        start = perf_counter()
        result = self.valid(text, translated)
        self.validation += perf_counter() - start
        self.validations += 1
        return result

    async def translate(self, text, *, protected_retry):
        start = perf_counter()
        self.retries += int(protected_retry)
        try:
            return await self.provider.translate(text, protected_retry=protected_retry)
        finally:
            self.retry_time += (perf_counter() - start) if protected_retry else 0

    async def prepare(self, text, beam):
        if beam not in BEAMS:
            raise ValueError("Неизвестный num_beams")
        self.warm_models()
        self.detected = None
        self.detection = self.validation = self.retry_time = 0.0
        self.retries = self.validations = 0
        self.provider.beams = beam
        start = perf_counter()
        error, english = None, None
        try:
            query = await self.service.prepare(text)
            if query.language not in ("ru", "mixed"):
                raise self.module.TranslationError("UNEXPECTED_SOURCE_LANGUAGE")
            english = query.search_text
        except self.module.TranslationError as exc:
            error = exc.code
        elapsed = perf_counter() - start
        tokenizer = self.provider._tokenizer
        return dict(translated_en=english, detected_language=self.detected, error_code=error,
                    validation_status="passed" if error is None else "failed" if (
                        self.validations or error == "TRANSLATION_VALIDATION_FAILED") else "not_completed",
                    retry_count=self.retries, translation_latency=elapsed, language_detection_latency=self.detection,
                    validation_latency=self.validation, protected_retry_latency=self.retry_time,
                    input_tokens=len(tokenizer.encode(text)),
                    output_tokens=len(tokenizer.encode(english)) if english is not None else None,
                    generation_parameters=dict(num_beams=beam, do_sample=False, max_input_tokens=512,
                                               max_new_tokens=512, retry_num_beams=1, protected_retry=True),
                    model_identity=self.identity)


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))


def chrf(reference, prediction, order=6, beta=2):
    if not prediction:
        return 0.0
    left, right = ("".join(value.split()) for value in (reference, prediction))
    precisions, recalls = [], []
    for n in range(1, order + 1):
        a, b = ngrams(left, n), ngrams(right, n)
        if a and b:
            count = sum((a & b).values())
            precisions.append(count / sum(b.values()))
            recalls.append(count / sum(a.values()))
    if not precisions:
        return 0.0
    p, r = (sum(x)/len(x) for x in (precisions, recalls))
    return (1 + beta**2) * p * r / (beta**2 * p + r) if p + r else 0.0


def corpus_bleu(pairs):
    correct, total = [0]*4, [0]*4
    reference_size = candidate_size = 0
    for ref, out in pairs:
        a, b = (re.findall(r"\w+|[^\w\s]", value) for value in (ref, out or ""))
        reference_size += len(a)
        candidate_size += len(b)
        for n in range(4):
            left, right = ngrams(a, n+1), ngrams(b, n+1)
            correct[n] += sum((left & right).values())
            total[n] += sum(right.values())
    if not all(total) or not correct[0]:
        return 0.0
    scores, smoothing = [], 1.0
    for num, den in zip(correct, total, strict=True):
        if num == 0:
            smoothing *= 2
        scores.append(math.log((num or 1/smoothing)/den))
    return math.exp(min(0, 1-reference_size/candidate_size) + sum(scores)/4)


def formal_scores(reference, translated, main):
    patterns = {
        "names_entities_formal": r"(?<!\w)(?:[A-Z][a-z]+|[A-Z]{2,}[A-Za-z0-9-]*)(?!\w)",
        "numbers_formal": rf"(?<!\w){main._NUMBER}(?!\w)",
        "units_formal": rf"(?<!\w){main._NUMBER}\s*{main._UNIT}(?!\w)",
        "abbreviations_formulas_formal": r"(?<!\w)(?:[A-Z]{2,}[A-Z0-9.-]*|[A-Za-z]+\d[\w.-]*|[\w.]+[=+*/^][\w.]+)(?!\w)",
    }
    stop = {"What", "Which", "How", "Does", "Did", "In", "For", "If", "When", "Could", "Would",
            "Can", "Do", "Is", "Are", "Was", "Were", "To", "By", "Where", "Why"}
    result = {}
    for name, expression in patterns.items():
        def pieces(text):
            return Counter(re.sub(r"\s+", "", value).replace(",", ".")
                           for value in re.findall(expression, text) if value not in stop)
        a, b = pieces(reference), pieces(translated)
        # Неприменимый тест сохраняется пустым.
        result[name] = sum((a & b).values()) / sum(a.values()) if a else None
    result["negation_formal"] = float(len(main._NEG_EN.findall(reference)) == len(main._NEG_EN.findall(translated)))
    return result
