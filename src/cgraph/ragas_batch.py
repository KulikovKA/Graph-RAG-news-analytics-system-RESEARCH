"""Пакетный синтез, проверка и перефразирование RAGAS v3."""

import asyncio
import json
import re
from collections import Counter, defaultdict
from itertools import islice

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from tqdm import tqdm

from cgraph import corpus200_ragas as pipeline
from cgraph.corpus200_ragas_api import InvalidResult, ProviderError, RunStopped, digest
from cgraph.ragas_router import RequestTooLarge, capture_requests, response_provenance


class BatchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    size: int = Field(default=4, ge=3, le=5)
    completion_base: int = Field(default=256, ge=64, le=1024)
    generation_tokens_per_item: int = Field(default=260, ge=96, le=1024)
    validation_tokens_per_item: int = Field(default=260, ge=96, le=1024)
    paraphrase_tokens_per_item: int = Field(default=110, ge=48, le=512)
    local_batch_size: int = Field(default=8, ge=1, le=32)


GENERATE = {
    "single_hop_specific": "Ask a focused, self-contained question about a specific fact from the single source.",
    "multi_hop_specific": "Ask a focused question requiring specific findings from both sources together.",
    "multi_hop_abstract": "Ask a higher-level synthesis or comparison that requires findings from both sources.",
}
GENERATE_RULE = (
    "For every task follow its persona, focus, style and length. Ask distinct fluent English questions about "
    "different answerable facts or relationships when possible. Each reference answer must support all material "
    "claims with the supplied sources. Avoid unsupported causal links and ambiguous references. If the task cannot "
    "be grounded, give empty query and answer. Return {items:[{id,query,answer}]}."
)
VALIDATE_RULE = (
    "Check every item independently using only the documents. Return "
    "{items:[{id,english,grounded,needed_document_ids,quotes,equivalent}]}. "
    "Set english to the JSON boolean true only if both question and answer are fluent, intelligible English "
    "without keyword lists, otherwise false. Never put answer text in english. grounded: the self-contained question has that "
    "answer and every material claim, link and comparison is supported. Reject guessing, ambiguous references and "
    "unsupported causation. Remove each document in turn. List its id only if the question can no longer be "
    "completely answered. Supply one exact, contiguous verbatim quote of at least 12 characters per necessary "
    "document as {document_id,quote}, with no ellipses, supporting the material findings. "
    "equivalent: true for originals, or for rewrites only if meaning, scope, answer and necessary evidence are unchanged."
)
REWRITE_RULE = (
    "Rewrite each question in natural English with substantially different wording. Keep exactly its meaning, scope, "
    "scientific entities, what is asked and what is needed to answer it. Do not copy the answer into the question. "
    "Use strategy to vary the wording across attempts. Return {items:[{id,question}]}."
)


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def text_fields(item, fields):
    return all(isinstance(item.get(key), str) for key in fields)


def verdict_shape(item):
    return (
        all(type(item.get(key)) is bool for key in ("english", "grounded", "equivalent"))
        and isinstance(item.get("needed_document_ids"), list)
        and all(isinstance(key, str) for key in item["needed_document_ids"])
        and isinstance(item.get("quotes"), list)
        and all(isinstance(quote, dict) and text_fields(quote, ("document_id", "quote")) for quote in item["quotes"])
    )


def schema_for(role):
    def obj(**properties):
        return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)

    text = {"type": "string"}
    flag = {"type": "boolean"}
    if role == "generation":
        item = obj(id=text, query=text, answer=text)
    elif role == "validation":
        item = obj(id=text, english=flag, grounded=flag, equivalent=flag,
                   needed_document_ids={"type": "array", "items": text},
                   quotes={"type": "array", "items": obj(document_id=text, quote=text)})
    else:
        item = obj(id=text, question=text)
    return dict(name=f"ragas_{role}_v3_1", strict=True, schema=obj(items={"type": "array", "items": item}))


def response_items(body):
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return []
    choice = choices[0]
    message = choice.get("message") or {}
    value = message.get("content")
    if not isinstance(value, str) or choice.get("finish_reason") not in ("stop", "length"):
        return []
    value = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", value.strip(), flags=re.I)
    try:
        parsed = json.loads(value)
    except ValueError:
        # При обрыве читаем только полностью разобранные объекты исходного массива.
        match = re.match(r'^\s*\{\s*"items"\s*:\s*\[', value)
        if not match or choice.get("finish_reason") != "length":
            return []
        parsed, position = [], match.end()
        decoder = json.JSONDecoder()
        while position < len(value):
            while position < len(value) and value[position].isspace():
                position += 1
            try:
                item, end = decoder.raw_decode(value, position)
            except ValueError:
                break
            parsed.append(item)
            position = end
            if value[position:position + 1] != ",":
                break
            position += 1
            while position < len(value) and value[position].isspace():
                position += 1
    rows = parsed.get("items") if isinstance(parsed, dict) else parsed
    if not isinstance(rows, list):
        return []
    return [dict(row, id=str(row["id"])) for row in rows
            if isinstance(row, dict) and type(row.get("id")) in (str, int)]


class BatchCalls:
    def __init__(self, gateway, store, settings, stop):
        self.gateway, self.store, self.settings, self.stop = gateway, store, settings, stop

    def items(self, role, rule, shared, tasks, valid, *, single=None):
        phase = "v3_" + role
        pending = [task for task in tasks if not (self.store.get(phase, task[0]) or {}).get("item")]
        size = 1 if self.gateway.force_single else self.settings.size
        for start in range(0, len(pending), size):
            self.request(role, phase, rule, shared, pending[start:start + size], valid, single=single)
        return {key: self.store.get(phase, key) for key, _ in tasks}

    def request(self, role, phase, rule, shared, tasks, valid, *, single=None, retry=False):
        if self.stop.is_set():
            raise RunStopped("Остановка запрошена")
        if len(tasks) == 1 and single is not None:
            key, _ = tasks[0]
            with capture_requests() as trace:
                try:
                    item = single(key)
                except InvalidResult:
                    item = None
            result = {"item": item, "requests": trace} if isinstance(item, dict) and valid(item) else {
                "error": "invalid_single_response", "requests": trace}
            self.store.put(phase, key, result)
            return
        # ID слота отделён от длинного постоянного ID в checkpoint.
        ids = [str(index) for index in range(len(tasks))]
        payload = shared | {"items": [dict(row, id=slot) for slot, (_, row) in zip(ids, tasks, strict=True)]}
        prompt = rule + (" Return a complete JSON object for every requested id." if retry else "")
        limit = self.settings.completion_base + len(tasks) * getattr(self.settings, role + "_tokens_per_item")
        try:
            schema = schema_for(role)
            response = self.gateway.complete(prompt + "\n" + compact_json(payload), system=pipeline.SOURCE_RULE,
                                             role=role, max_completion_tokens=limit, schema=schema)
            rows = response_items(response)
            provenance = response_provenance(response, schema["name"])
        except RequestTooLarge:
            if len(tasks) == 1:
                raise
            rows, provenance = [], {}
        except InvalidResult:
            rows, provenance = [], {}
        index_counts = Counter(row["id"] for row in rows
                               if isinstance(row, dict) and isinstance(row.get("id"), str))
        accepted = {row["id"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)
                    and index_counts[row["id"]] == 1 and valid(row)}
        missing = []
        with self.store.transaction() as db:
            for slot, task in zip(ids, tasks, strict=True):
                if slot in accepted:
                    self.store.write(db, phase, task[0], {"item": accepted[slot], "requests": [provenance]})
                else:
                    missing.append(task)
        if not missing:
            return
        if len(tasks) > 1:
            size = 1 if not accepted and single is not None and provenance else max(1, len(tasks) // 2)
            for start in range(0, len(missing), size):
                self.request(role, phase, rule, shared, missing[start:start + size], valid, single=single)
        elif not retry:
            self.request(role, phase, rule, shared, missing, valid, retry=True)
        else:
            self.store.put(phase, tasks[0][0], {"error": "invalid_batch_response"})


def task_key(job, scenario):
    return job + ":" + digest(scenario.model_dump(mode="json"))


def scenario_contexts(synthesizer, scenario):
    if synthesizer.multi:
        return synthesizer.make_contexts(scenario)
    return [scenario.nodes[0].properties["page_content"]]


def synthesize(synthesizer, job, category, scenarios, calls):
    from ragas.dataset_schema import SingleTurnSample

    synthesizer.job, synthesizer.store = job, calls.store
    groups, samples = defaultdict(dict), {}
    for index, scenario in enumerate(scenarios):
        key = task_key(job, scenario)
        legacy = calls.store.get("raw_sample", key)
        if legacy is not None:
            samples[index] = SingleTurnSample.model_validate(legacy)
        else:
            source = tuple(scenario_contexts(synthesizer, scenario))
            groups[source][index] = (key, scenario)
    for contexts, group in groups.items():
        personas = {scenario.persona.name: scenario.persona.role_description for _, scenario in group.values()}
        tasks = {key: dict(persona=scenario.persona.name, style=scenario.style.value, length=scenario.length.value,
                           focus=scenario.combinations if synthesizer.multi else scenario.term)
                 for key, scenario in group.values()}
        by_key = dict(group.values())

        def stock(key):
            from cgraph.corpus200_ragas_graph import RagasLLM

            old = synthesizer.llm
            if old is None:
                raise InvalidResult("Модель штатного синтеза отсутствует")
            synthesizer.llm = RagasLLM(old.gateway, old.executor)
            try:
                sample = asyncio.run(synthesizer.generate_sample(by_key[key]))
                return {"query": sample.user_input, "answer": sample.reference}
            finally:
                synthesizer.llm = old

        results = calls.items("generation", GENERATE[category] + " " + GENERATE_RULE,
                              {"sources": contexts, "personas": personas}, list(tasks.items()),
                              lambda row: text_fields(row, ("query", "answer")), single=stock)
        for index, (key, scenario) in group.items():
            item = results[key].get("item")
            sample = SingleTurnSample(user_input=item["query"] if item else None,
                                      reference=item["answer"] if item else None,
                                      reference_contexts=list(contexts), persona_name=scenario.persona.name,
                                      query_style=scenario.style.name, query_length=scenario.length.name)
            calls.store.put("raw_sample", key, sample.model_dump(mode="json"))
            samples[index] = sample
    return [samples[index] for index in range(len(scenarios))]


def select_scenarios(view, category, job, count, seed, llm, store):
    from ragas.exceptions import LLMDidNotFinishException, RagasOutputParserException
    from ragas.testset.persona import Persona

    from cgraph.corpus200_ragas_graph import PERSONAS, SYNTHESIZERS, seeded_random

    synthesizer = SYNTHESIZERS[category](llm=llm)
    synthesizer.job, synthesizer.store = job, store
    try:
        with seeded_random(seed):
            scenarios = asyncio.run(synthesizer.generate_scenarios(
                count, view, [Persona(name=name, role_description=description) for name, description in PERSONAS],
            ))
    except (LLMDidNotFinishException, RagasOutputParserException):
        scenarios = []
    return synthesizer, scenarios


def source_group(row):
    return tuple(sorted((ctx["document_id"], ctx["text_sha256"], ctx["start"], ctx["end"]) for ctx in row["contexts"]))


class BatchQuestions(pipeline.Questions):
    def __init__(self, *args, settings, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = BatchCalls(self.gateway, self.store, settings, self.stop)

    def original_batch(self, view, category, seed, progress, generate_batch):
        job = digest([category, seed, [str(node.id) for node in view.nodes]])
        if self.stop.is_set():
            raise RunStopped("Остановка запрошена")
        if self.store.get("job", job) is not None:
            return
        synthesizer, scenarios = select_scenarios(view, category, job, self.calls.settings.size,
                                                  seed, self.llm, self.store)
        keys = [f"{job}:{index}" for index in range(len(scenarios))]
        samples = synthesize(synthesizer, job, category, scenarios, self.calls)
        candidates = []
        for key, sample, scenario in zip(keys, samples, scenarios, strict=True):
            if self.store.get("candidate", key) is not None:
                continue
            try:
                row = pipeline.question_row("q-" + digest(key)[:32], category, sample, view)
                candidates.append((key, row, None))
                provenance = self.store.get("v3_generation", task_key(job, scenario)) or {}
                if provenance.get("requests"):
                    self.store.put("candidate_trace", key, {"generation": provenance["requests"]})
            except InvalidResult as exc:
                self.reject(key, category, "original", exc)
        self.adjudicate(candidates, category, "original", progress)
        self.store.put("job", job, {"category": category, "scenario_count": len(samples)})

    def adjudicate(self, candidates, category, variant, progress):
        groups = defaultdict(list)
        for key, row, original in candidates:
            if self.store.get("candidate", key) is None:
                groups[source_group(row)].append((key, row, original))
        for group in groups.values():
            self.adjudicate_group(group, category, variant, progress)

    def adjudicate_group(self, pending, category, variant, progress):
        texts = [pipeline.normalized(row["question"]) for _, row, _ in pending]
        embed = getattr(self.embeddings, "embed_documents", None)
        vectors = embed(texts) if embed is not None else [self.embeddings.embed_query(text) for text in texts]
        pending = [(record, (text, np.asarray(vector))) for record, text, vector in zip(pending, texts, vectors, strict=True)]
        ceiling = self.quota[category][variant]
        while pending and self.counts[category, variant] < ceiling:
            if self.stop.is_set():
                raise RunStopped("Остановка запрошена")
            ready, peers, later = [], [], []
            slots = min(self.calls.settings.size, ceiling - self.counts[category, variant])
            for (key, row, original), indexed in pending:
                if len(ready) == slots:
                    later.append(((key, row, original), indexed))
                    continue
                try:
                    _, accepted_matches = self.duplicates.local(row, self.duplicates.items, indexed)
                except InvalidResult as exc:
                    self.reject(key, category, variant, exc)
                    continue
                try:
                    _, possible_duplicate = self.duplicates.local(row, peers, indexed)
                except InvalidResult:
                    possible_duplicate = True
                if possible_duplicate:
                    later.append(((key, row, original), indexed))
                    peers.append((row, *indexed))
                    continue
                try:
                    self.duplicates.semantic(row, accepted_matches)
                except InvalidResult as exc:
                    self.reject(key, category, variant, exc)
                    continue
                peers.append((row, *indexed))
                ready.append((key, row, original, indexed))
            self.validate(ready, category, variant, progress)
            pending = later

    def validate(self, rows, category, variant, progress):
        if not rows:
            return
        contexts = sorted(rows[0][1]["contexts"], key=lambda ctx: ctx["document_id"])
        documents = [{"document_id": ctx["document_id"], "text": ctx["text"]} for ctx in contexts]
        tasks, old, historical = [], {}, {}
        for key, row, original, _ in rows:
            cached = self.gateway.cached(pipeline.validation_prompt(row, original), system=pipeline.SOURCE_RULE,
                                         role="validation")
            if cached is not None:
                try:
                    old[key] = self.gateway.parse_object(cached)
                    historical[key] = response_provenance(cached)
                except InvalidResult:
                    pass
            if key not in old:
                tasks.append((key, pipeline.validation_item(row, original)))
        by_key = {key: (row, original) for key, row, original, _ in rows}

        def stock(key):
            row, original = by_key[key]
            prompt = pipeline.validation_prompt(row, original)
            return self.gateway.object(prompt, system=pipeline.SOURCE_RULE, role="validation")

        verdicts = self.calls.items("validation", VALIDATE_RULE, {"documents": documents}, tasks, verdict_shape,
                                   single=stock)
        for key, row, original, indexed in rows:
            if self.stop.is_set():
                raise RunStopped("Остановка запрошена")
            try:
                verdict = old[key] if key in old else verdicts[key].get("item")
                if verdict is None:
                    raise InvalidResult(verdicts[key]["error"])
                row["evidence"] = pipeline.verify_verdict(verdict, row, original)
            except InvalidResult as exc:
                self.reject(key, category, variant, exc)
                self.refresh(progress)
                continue
            trace = self.store.get("candidate_trace", key) or {}
            trace["validation"] = [historical[key]] if key in historical else verdicts[key].get("requests", [])
            self.store.put("candidate_trace", key, trace)
            self.commit(key, row, category, variant, indexed)
            self.refresh(progress)
            progress.update()

    def paraphrases(self):
        rows = self.store.rows("question")
        done = {row["original_question_id"] for row in rows if row["variant"] == "paraphrase"}
        for category in pipeline.CATEGORIES:
            ceiling = self.quota[category]["paraphrase"]
            original = (row for row in rows if row["variant"] == "original" and row["question_type"] == category
                        and row["question_id"] not in done)
            groups = defaultdict(list)
            for row in sorted(original, key=lambda row: digest([self.config.seed, row["question_id"]])):
                groups[source_group(row)].append(row)
            with tqdm(total=ceiling, initial=self.counts[category, "paraphrase"], desc=category,
                      unit="paraphrase") as progress:
                for group in groups.values():
                    available = iter(group)
                    while self.counts[category, "paraphrase"] < ceiling:
                        size = min(self.calls.settings.size, ceiling - self.counts[category, "paraphrase"])
                        current = list(islice(available, size))
                        if not current:
                            break
                        self.rewrite_pack(current, category, progress)
                    if self.counts[category, "paraphrase"] == ceiling:
                        break
            if self.counts[category, "paraphrase"] != ceiling:
                raise ProviderError(f"{category}: варианты исчерпаны, {self.counts[category, 'paraphrase']}/{ceiling}")

    def rewrite_pack(self, originals, category, progress):
        for attempt in range(self.config.paraphrase_attempts):
            if self.stop.is_set():
                raise RunStopped("Остановка запрошена")
            todo, tasks, old = [], [], {}
            for original in originals:
                key = f"paraphrase:{original['question_id']}:{attempt}"
                if self.store.get("candidate", key) is not None:
                    continue
                todo.append((key, original))
                cached = self.gateway.cached(pipeline.rewrite_prompt(original, attempt), system=pipeline.SOURCE_RULE,
                                             role="paraphrase")
                if cached is not None:
                    try:
                        old[key] = self.gateway.parse_object(cached).get("question")
                    except InvalidResult:
                        pass
                if key not in old:
                    tasks.append((key, {"question": original["question"], "answer": original["reference_answer"]}))
            by_key = dict(todo)
            rewritten = self.calls.items("paraphrase", REWRITE_RULE, {"strategy": attempt}, tasks,
                                         lambda row: text_fields(row, ("question",)),
                                         single=lambda key: self.gateway.object(pipeline.rewrite_prompt(by_key[key], attempt),
                                                                  system=pipeline.SOURCE_RULE, role="paraphrase"))
            pending = []
            for key, original in todo:
                try:
                    if key not in old and "error" in rewritten[key]:
                        raise InvalidResult(rewritten[key]["error"])
                    question = old[key] if key in old else rewritten[key]["item"]["question"]
                    pending.append((key, pipeline.rewrite_row(original, question), original))
                    if key not in old:
                        self.store.put("candidate_trace", key, {"paraphrase": rewritten[key].get("requests", [])})
                except InvalidResult as exc:
                    self.reject(key, category, "paraphrase", exc)
            self.adjudicate(pending, category, "paraphrase", progress)
            originals = [original for original in originals if not any(
                (self.store.get("candidate", f"paraphrase:{original['question_id']}:{index}") or {}).get("reason") == "accepted"
                for index in range(attempt + 1)
            )]
            if not originals:
                break
