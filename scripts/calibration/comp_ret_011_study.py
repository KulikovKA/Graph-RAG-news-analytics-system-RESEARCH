"""Выполнение аппаратных сравнений и восстановление по ячейкам."""

import asyncio
from argparse import Namespace
from contextlib import ExitStack
from dataclasses import asdict
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import numpy as np
import psutil
from tqdm import tqdm

from calibration import comp_ret_010_protocol as p
from calibration import comp_ret_011_backends as hw
from calibration import comp_ret_011_report as reporting
from calibration import comp_ret_011_retrieval as ret
from calibration import hymt3_local as local
from calibration.comp_ret_011_telemetry import GpuSampler
from run_comp_ret_004 import GIB, ResourceGuard


EMBEDDING = {"B0": None, "B1": hw.CPU, "B2": hw.DML, "B3": hw.VITIS}
VECTOR = {"C0": None, "C1": hw.DML, "C2": hw.VITIS}


class Resources:
    def __init__(self, args, adapters=()):
        self.args = args
        self.stop = Event()
        self.process = psutil.Process()
        luids = {a["luid"] for a in adapters if a["vendor"] == 0x1002 and "780m" in a["name"].lower()}
        self.gpu = GpuSampler(self.process, luids)
        self.failure = None
        self.reset()
        self.guard = ResourceGuard(args, self.check)

    def reset(self):
        self.peak_process = self.peak_tree = 0
        self.gpu.reset()

    def observe(self):
        self.peak_process = max(self.peak_process, self.process.memory_info().rss)
        self.peak_tree = max(self.peak_tree, local.process_tree_rss())
        local.memory_check(self.peak_tree, psutil.virtual_memory().available, self.args.max_rss_gib * GIB)

    def check(self):
        if self.failure:
            raise self.failure
        self.observe()

    def __enter__(self):
        def monitor():
            while not self.stop.wait(0.05):
                try:
                    self.observe()
                except MemoryError as exc:
                    self.failure = exc
                    return

        self.guard()
        self.gpu.__enter__()
        self.monitor = Thread(target=monitor, daemon=True)
        self.monitor.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.monitor.join()
        self.gpu.__exit__(*_)

    def metrics(self):
        self.check()
        observation = self.gpu.request_peak.copy()
        for kind in ("shared", "dedicated"):
            if (value := observation.get(f"gpu_{kind}_bytes")) is not None:
                observation[f"gpu_{kind}_gib"] = value / GIB
        return dict(process_rss_gib=self.peak_process / GIB, tree_rss_gib=self.peak_tree / GIB,
                    device_memory="WMI sampled" if "gpu_shared_bytes" in observation else hw.NOT_AVAILABLE,
                    device_utilization=observation.get("gpu_busiest_engine_percent", hw.NOT_AVAILABLE),
                    npu_telemetry=hw.NOT_AVAILABLE, **observation)


def backend_profiles(gpu, extra=None):
    rows = (hw.HardwareProfile("H0", "A0", "B0", "C0"), hw.HardwareProfile("H1", gpu, "B0", "C0"),
            hw.HardwareProfile("H2", gpu, "B2", "C1"), hw.HardwareProfile("H3", gpu, "B3", "C2"))
    if extra and tuple(extra) not in {(row.translation, row.embedding, row.vector) for row in rows}:
        rows = (*rows, hw.HardwareProfile("H4", *extra))
    return rows


def result(rows, quality, backends, **details):
    return dict(measurements=rows, quality=quality, details=dict(details, backends=backends),
                status="COMPLETE" if any(r["status"] == "COMPLETE" for r in backends.values()) else "BLOCKED")


def admission(rows):
    return sum(row["accepted"] for row in rows) / len(rows)


def translation_agreement(rows, cohort):
    cpu = {row["sample"]: row for row in rows if row["mode"] == "A0" and row["cohort"] == cohort
           and row["phase"] == "warm"}
    for row in rows:
        if row["cohort"] == cohort and row["sample"] in cpu and row["phase"] == "warm":
            reference = cpu[row["sample"]]
            row.update(equal_cpu_text=row["text"] == reference["text"], equal_cpu_raw=row["raw"] == reference["raw"])


def warm_p50(rows):
    values = [row["latency_seconds"] for row in rows if row.get("latency_seconds") is not None]
    return float(np.percentile(values, 50)) if values else float("inf")


def mode_p50(rows, cohort, mode):
    return warm_p50([r for r in rows if r["mode"] == mode and r["cohort"] == cohort and r["phase"] == "warm"])


def faster(stage, cohort, mode, base):
    if not stage:
        return False
    rows = stage["measurements"]
    reference = {r["sample"]: r for r in rows if r["cohort"] == cohort and r["mode"] == base
                 and r["phase"] == "warm" and r["latency_seconds"] is not None}
    matches = [r for r in rows if r["cohort"] == cohort and r["mode"] == mode and r["phase"] == "warm"
               and r["latency_seconds"] is not None and r["sample"] in reference]
    return bool(matches) and warm_p50(matches) < warm_p50([reference[r["sample"]] for r in matches])


def fastest_mode(stage, cohort, base):
    if not stage:
        return base
    valid = [mode for mode, value in stage["details"]["backends"].items()
             if value["status"] == "COMPLETE" and faster(stage, cohort, mode, base)]
    return min(valid, key=lambda mode: mode_p50(stage["measurements"], cohort, mode)) if valid else base


def batch16_chunks(chunks, count):
    ordered = sorted(chunks, key=lambda row: p.digest([reporting.SEED, row["id"]]))
    if len(ordered) < 16 or len({chunk["id"] for chunk in ordered}) != len(ordered):
        raise ValueError("B16 требует минимум 16 уникальных ID из FROZEN-индекса")
    # Берём следующий блок из той же перестановки, переходя к началу на границе индекса.
    return {f"chunks-{i:02}": [ordered[(16 * i + j) % len(ordered)] for j in range(16)] for i in range(count)}


class Study:
    def __init__(self, args, identity, pairs, profiles, meta, pilot, archive, hardware, ort, resources,
                 recovered_translation=None):
        self.args, self.identity, self.pairs, self.profiles, self.meta = args, identity, pairs, profiles, meta
        self.pilot, self.archive, self.hardware, self.ort, self.resources = pilot, archive, hardware, ort, resources
        self.store = p.Checkpoints(args.output / "checkpoints", p.digest(identity))
        self.output = args.output
        self.recovered_translation = recovered_translation or {}

    def retrieval(self, stack, threads=None):
        import torch
        from threadpoolctl import threadpool_limits

        original_threads = torch.get_num_threads()
        threads = threads or self.args.torch_threads
        torch.set_num_threads(threads)
        stack.callback(torch.set_num_threads, original_threads)
        stack.enter_context(threadpool_limits(limits=threads))
        arguments = Namespace(**dict(vars(self.args), torch_threads=threads))
        return stack.enter_context(ret.frozen_runtime(arguments, self.profiles, self.meta))

    def checkpoint(self, kind, key, work):
        row = self.store.get(kind, key)
        if row is None:
            self.resources.guard()
            row = work()
            self.resources.guard()
            self.store.put(kind, key, row)
        return row

    def ort_worker(self, stack, provider, label):
        if provider is None:
            return None
        self.ort[provider].check()
        if self.hardware["packages"]["onnx"] is None:
            raise hw.Unsupported("Для экспорта требуется onnx в исследовательском окружении")
        return stack.enter_context(hw.OrtWorker(self.ort[provider], self.args.torch_threads,
                                               self.output / "logs" / "ort" / label, self.resources.guard))

    def embedding(self, stack, mode, label):
        worker = self.ort_worker(stack, EMBEDDING[mode], label)
        artifacts = self.identity["npu_artifacts"].get("embedding") if mode == "B3" else None
        return hw.E5Embedding(self.identity["embedding"]["model"], worker, self.output / "onnx" / "embedding",
                              p.digest(self.identity["embedding"]), artifacts)

    def vector(self, stack, mode, label):
        worker = self.ort_worker(stack, VECTOR[mode], label)
        artifacts = self.identity["npu_artifacts"].get("vector") if mode == "C2" else None
        return hw.ExactVectorSearch(worker, self.output / "onnx" / "vector", artifacts)

    def translation(self, stack, mode, label):
        if self.hardware["llama_path"] is None:
            raise hw.Unsupported(self.hardware.get("llama_error", "llama-server отсутствует"))
        log = self.output / "logs" / "llama" / f"{label}-{mode}-{uuid4().hex}.log"
        return stack.enter_context(hw.translation_session(self.args, mode, self.hardware, self.identity["translation"],
                                                         self.identity["server"], log))

    def measure(self, stage, cohort, mode, phase, sample, work):
        def record():
            self.resources.reset()
            output = work()
            return dict(output, stage=stage, cohort=cohort, mode=mode, phase=phase, sample=sample,
                        **self.resources.metrics())

        return self.checkpoint("measurements", (stage, cohort, mode, phase, sample), record)

    def completed(self, stage, cohort, mode, inputs):
        keys = [("warm", sample) for sample in inputs]
        rows = [self.store.get("measurements", (stage, cohort, mode, phase, sample))
                for phase, sample in [("cold", "first"), *keys]]
        return rows if all(r is not None for r in rows) else None

    def collect(self, stage, cohort, mode, inputs, work, warmup=None):
        stored = self.completed(stage, cohort, mode, inputs)
        if stored:
            return stored
        if warmup is None:
            def warmup():
                return work(next(iter(inputs)))
        cold_key = (stage, cohort, mode, "cold", "first")
        cold = self.store.get("measurements", cold_key)
        if cold is None:
            cold = self.measure(*cold_key, warmup)
        else:
            warmup()
        rows = [cold]
        for sample in tqdm(inputs, desc=f"EXP-21{stage} {mode} {cohort}", unit="запрос"):
            rows.append(self.measure(stage, cohort, mode, "warm", sample, lambda: work(sample)))
        return rows

    def quality_query(self, retrieval, modes, qid, text, *, historical=False, contexts=None):
        state = None
        rows = {}
        for trial in self.profiles:
            key = (qid, p.digest(text), trial.key, *modes)
            row = self.store.get("quality", key)
            if row is not None:
                rows[trial.method] = row
                continue
            self.resources.guard()
            if text is None:
                row = dict({name: 0.0 for name in ret.QUALITY}, origin="blocked")
            elif historical and self.archive[0][qid]["text"] == text:
                row = dict(self.archive[1][qid, trial.method], origin="COMP-RET-010C")
            else:
                context = (contexts or {}).get(trial.method)
                if context is None:
                    if state is None:
                        state = retrieval.prepare(qid, text)
                    context, _ = retrieval.context(state, trial)
                row = dict(asyncio.run(retrieval.score(qid, trial, context)), origin="evaluated")
            self.store.put("quality", key, row)
            rows[trial.method] = row
        return rows

    @staticmethod
    def pairs_of_quality(comparison, cpu, candidate):
        if set(cpu) != set(candidate):
            raise ValueError(f"Непарные вопросы: {comparison}")
        return [dict(row, comparison=comparison, role=role, question_id=qid, method=method)
                for role, source in (("cpu", cpu), ("candidate", candidate))
                for qid, metrics in source.items() for method, row in metrics.items()]

    def pilot_quality(self, retrieval, label, embedding_mode, vector_mode):
        modes = embedding_mode, vector_mode
        with ExitStack() as stack:
            encoder = self.embedding(stack, embedding_mode, label)
            vector = self.vector(stack, vector_mode, label) if vector_mode != "C0" else None
            retrieval.configure(encoder, vector)
            stack.callback(retrieval.configure, retrieval.embedding, None)
            return {qid: self.quality_query(retrieval, modes, qid, self.archive[0][qid]["text"])
                    for row in tqdm(self.pilot, desc=f"{label} FROZEN", unit="вопрос")
                    if (qid := row["question_id"])}

    def translate_phase(self, mode, cohort, rows):
        questions = {row["question_id"]: row["question_ru"] for row in rows}
        complete = self.completed("A", cohort, mode, questions)
        if complete:
            return complete
        if mode == "A0" and cohort in self.recovered_translation:
            for row in self.recovered_translation[cohort]:
                self.store.put("measurements", ("A", cohort, mode, row["phase"], row["sample"]), row)
            return self.completed("A", cohort, mode, questions)
        with ExitStack() as stack:
            client, stats, guard = self.translation(stack, mode, cohort)

            def warm():
                result = client.translate(local.WARMUP)
                return dict(result, **stats, placement=client.evidence)

            def measure(qid):
                guard()
                result = client.translate(questions[qid])
                known = self.archive[0][qid]
                return dict(result, equal_archived_text=result["text"] == known["text"],
                            equal_archived_raw=result["raw"] == known["raw"])

            return self.collect("A", cohort, mode, questions, measure, warm)

    def a(self, stack):
        rows, quality, status, pilot_data = [], [], {}, {}
        for mode in ("A0", "A1", "A2"):
            try:
                values = self.translate_phase(mode, "pilot", self.pilot)
                rows.extend(values)
                pilot_data[mode] = values[1:]
                status[mode] = dict(status="COMPLETE", placement=values[0]["placement"])
            except hw.Unsupported as exc:
                status[mode] = dict(status="UNSUPPORTED", reason=str(exc))
        if "A0" not in pilot_data:
            return result(rows, quality, status)
        baseline_admission = admission(pilot_data["A0"])
        candidates = [m for m in ("A1", "A2") if m in pilot_data
                      and admission(pilot_data[m]) >= baseline_admission - 1 / len(self.pilot)]
        best = min(candidates, key=lambda mode: warm_p50(pilot_data[mode])) if candidates else None
        translation_agreement(rows, "pilot")
        full = {}
        for mode in filter(None, ("A0", best)):
            try:
                values = self.translate_phase(mode, "full", self.pairs)
                full[mode] = values[1:]
                rows.extend(values)
            except hw.Unsupported as exc:
                status[mode] = dict(status="UNSUPPORTED", reason=str(exc))
                best = None
                break
        translation_agreement(rows, "full")
        if best:
            texts = {m: {r["sample"]: r["text"] for r in full[m]} for m in ("A0", best)}
            retrieval = None
            if any(text is not None and text != self.archive[0][qid]["text"]
                   for values in texts.values() for qid, text in values.items()):
                retrieval = self.retrieval(stack, threads=1)
                retrieval.configure(self.embedding(stack, "B0", "A-frozen"), None)

            def compare(mode):
                return {qid: self.quality_query(retrieval, ("B0-frozen-threads1", "C0"), qid, text, historical=True)
                        for qid, text in tqdm(texts[mode].items(), desc=f"{mode} C2 quality")}

            quality = self.pairs_of_quality(f"A/{best}", compare("A0"), compare(best))
        return result(rows, quality, status, selected_gpu=best, cpu_source=self.identity.get("recovered_a0"),
                      pilot_admission={mode: admission(values) for mode, values in pilot_data.items()})



    def b(self, stack):
        retrieval = self.retrieval(stack)
        batches = batch16_chunks(retrieval.runtime.baseline.chunks, len(self.pilot))
        query = {qid: [self.archive[0][qid]["text"] or row["question_en"]] for row in self.pilot
                 if (qid := row["question_id"])}
        passages = {sample: [row["text"] for row in rows] for sample, rows in batches.items()}
        rows, quality, status, refs = [], [], {}, {}
        baseline_quality = None
        matrix, ids, top, floor = self.dense_parameters(retrieval)

        for mode in EMBEDDING:
            try:
                modes_rows = []
                with ExitStack() as backend:
                    encoder = self.embedding(backend, mode, f"B-{mode}")
                    for cohort, inputs in (("batch1", query), ("batch16", passages)):
                        def measure(sample):
                            batch = inputs[sample]
                            vectors, info = encoder.measure(batch)
                            data = dict(info, items=len(batch), throughput=len(batch) / info["latency_seconds"],
                                        setup_seconds=encoder.setup_seconds, sessions=encoder.sessions.copy())
                            if mode == "B0":
                                return dict(data, vectors=vectors.tolist(), cosine=1.0, cosine_error=0.0, l2=0.0,
                                            overlap=1.0 if cohort == "batch1" else None)
                            reference = refs[sample]
                            cos = np.sum(reference * vectors, axis=1).clip(-1, 1)
                            l2 = np.linalg.norm(reference - vectors, axis=1)
                            ids_overlap = None
                            if cohort == "batch1":
                                a = ret.ordered_top(matrix @ reference[0], ids, top, floor)
                                b = ret.ordered_top(matrix @ vectors[0], ids, top, floor)
                                ids_overlap = ret.overlap(a, b)
                            data.update(cosine=float(cos.mean()), cosine_error=float((1 - cos).mean()),
                                        min_cosine=float(cos.min()), l2=float(l2.mean()),
                                        max_l2=float(l2.max()), overlap=ids_overlap)
                            return data

                        measured = self.collect("B", cohort, mode, inputs, measure)
                        modes_rows.extend({k: v for k, v in r.items() if k != "vectors"} for r in measured)
                        if mode == "B0":
                            refs.update({r["sample"]: np.asarray(r["vectors"]) for r in measured[1:]})
                encoder.model = None
                rows.extend(modes_rows)
                if mode == "B1" and any(r.get("max_l2", 0) > 0.002 or r.get("min_cosine", 1) < 0.99999
                                        for r in modes_rows if r["phase"] == "warm"):
                    status[mode] = dict(status="FAIL", reason="ONNX CPU parity: cosine/L2 вне допуска")
                    break
                evaluated = self.pilot_quality(retrieval, f"B-quality-{mode}", mode, "C0")
                if mode == "B0":
                    baseline_quality = evaluated
                else:
                    quality.extend(self.pairs_of_quality(f"B/{mode}", baseline_quality, evaluated))
                status[mode] = dict(status="COMPLETE")
            except hw.Unsupported as exc:
                status[mode] = dict(status="UNSUPPORTED", reason=str(exc))
                if mode == "B1":
                    break
        for mode in EMBEDDING.keys() - status.keys():
            try:
                self.ort[EMBEDDING[mode]].check()
                status[mode] = dict(status="BLOCKED", reason="Требуется PASS для B1 ONNX CPU parity")
            except hw.Unsupported as exc:
                status[mode] = dict(status="UNSUPPORTED", reason=str(exc))
        return result(rows, quality, status,
                      batch16_chunk_ids={sample: [row["id"] for row in rows] for sample, rows in batches.items()})

    def dense_parameters(self, retrieval):
        baseline = retrieval.runtime.provenance["selected"]["dense"]
        matrix = retrieval.dense
        ids = [row["id"] for row in retrieval.runtime.baseline.chunks]
        top = next(v.profile["top_k"] for v in self.profiles if v.method == "dense")
        return matrix, ids, top, baseline["cosine"]

    def c(self, stack):
        retrieval = self.retrieval(stack)
        matrix, ids, top, floor = self.dense_parameters(retrieval)
        requests = {}
        with ExitStack() as backend:
            embedder = self.embedding(backend, "B0", "C-queries")
            for row in tqdm(self.pilot, desc="C · закреплённые query vectors", unit="вопрос"):
                qid = row["question_id"]
                text = self.archive[0][qid]["text"] or row["question_en"]
                requests[qid] = np.asarray(self.checkpoint("c-queries", (qid, p.digest(text), "B0"),
                                                           lambda: embedder.encode([text])[0].tolist()))
        embedder.model = None
        rows, quality, statuses = [], [], {}
        baseline_quality = None
        for mode in VECTOR:
            try:
                with ExitStack() as backend:
                    vector = self.vector(backend, mode, mode)
                    reference = hw.ExactVectorSearch()

                    def measure(qid):
                        got, ranking, timing = ret.search_observation(vector, matrix, requests[qid], ids, top, floor)
                        if mode == "C0":
                            expected, expected_rank = got, ranking
                        else:
                            expected, expected_rank, _ = ret.search_observation(
                                reference, matrix, requests[qid], ids, top, floor)
                        return dict(timing, **ret.score_distance(expected, got), overlap=ret.overlap(expected_rank, ranking),
                                    ranking_equal=ranking == expected_rank, ranking=ranking,
                                    matrix_bytes=matrix.nbytes, sessions=vector.sessions.copy())

                    computed = self.collect("C", "dense", mode, requests, measure)
                rows.extend(computed)
                evaluated = self.pilot_quality(retrieval, f"C-quality-{mode}", "B0", mode)
                if mode == "C0":
                    baseline_quality = evaluated
                else:
                    quality.extend(self.pairs_of_quality(f"C/{mode}", baseline_quality, evaluated))
                statuses[mode] = dict(status="COMPLETE")
            except hw.Unsupported as exc:
                statuses[mode] = dict(status="UNSUPPORTED", reason=str(exc))
        return result(rows, quality, statuses, dense_matrix_shape=list(matrix.shape),
                      entity_matrix_shapes=[list(value.shape) for value in retrieval.linker.vectors])



    def d(self, stack, earlier):
        retrieval = self.retrieval(stack)
        a = earlier.get("A", {}).get("details", {})
        gpu = a.get("selected_gpu", "A2")
        fastest = (
            gpu if gpu and faster(earlier.get("A"), "pilot", gpu, "A0") else "A0",
            fastest_mode(earlier.get("B"), "batch1", "B0"),
            fastest_mode(earlier.get("C"), "dense", "C0"),
        )
        profiles = backend_profiles(gpu, fastest)
        timed_profile = next(profile for profile in self.profiles if profile.method == "hybrid_graph")
        rows, quality, statuses, pilot_quality = [], [], {}, {}
        questions = {item["question_id"]: item["question_ru"] for item in self.pilot}
        prior_b1 = earlier.get("B", {}).get("details", {}).get("backends", {}).get("B1", {})
        parity = prior_b1.get("status")
        b1_reason = prior_b1.get("reason")
        for profile in profiles:
            if self.args.profile and profile.name not in ("H0", self.args.profile):
                continue
            if profile.translation is None:
                statuses[profile.name] = dict(status="UNSUPPORTED", reason="Нет рабочего GPU-кандидата EXP-21A")
                continue
            try:
                for provider in (EMBEDDING[profile.embedding], VECTOR[profile.vector]):
                    if provider is not None:
                        self.ort[provider].check()
                if profile.embedding != "B0" and parity is None:
                    try:
                        self.d_parity()
                        parity = "COMPLETE"
                    except hw.Unsupported as exc:
                        parity, b1_reason = "BLOCKED", str(exc)
                if profile.embedding != "B0" and parity != "COMPLETE":
                    raise hw.Unsupported(f"Требуется PASS для CPU ONNX parity: {b1_reason}")
                observed, evaluated = self.d_pilot(retrieval, profile, timed_profile, questions)
                warm = observed[1:]
                rows.extend({k: v for k, v in r.items() if k != "context_windows"} for r in observed)
                pilot_quality[profile.name] = evaluated
                statuses[profile.name] = dict(status="COMPLETE", profile=asdict(profile),
                                              context_ready=sum(r["context_ready"] for r in warm))
                if profile.name != "H0" and "H0" in pilot_quality:
                    quality.extend(self.pairs_of_quality(f"D/pilot/{profile.name}", pilot_quality["H0"],
                                                         pilot_quality[profile.name]))
            except hw.Unsupported as exc:
                statuses[profile.name] = dict(status="UNSUPPORTED", reason=str(exc), profile=asdict(profile))
        if "H0" not in pilot_quality:
            return dict(result(rows, quality, statuses, selected=None), status="BLOCKED")
        pilot_stats = reporting.quality_summary(quality, self.meta)
        candidates = [profile for profile in profiles if profile.name != "H0" and profile.name in pilot_quality
                      and reporting.eligible(pilot_stats, f"D/pilot/{profile.name}", "CALIBRATION", require_ci=False)
                      and faster({"measurements": rows}, "pilot", profile.name, "H0")
                      and statuses[profile.name]["context_ready"] >= statuses["H0"]["context_ready"] - 1]
        chosen = min(candidates, key=lambda profile: mode_p50(rows, "pilot", profile.name)) if candidates else None
        cpu = self.validate_profile(retrieval, profiles[0])
        candidate = None
        if chosen:
            try:
                candidate = self.validate_profile(retrieval, chosen)
            except hw.Unsupported as exc:
                statuses[chosen.name].update(status="UNSUPPORTED", reason=str(exc))
        if candidate is not None:
            comparison = f"D/full/{chosen.name}"
            paired = self.pairs_of_quality(comparison, cpu, candidate)
            quality.extend(paired)
            passed = reporting.eligible(reporting.quality_summary(paired, self.meta), comparison, "HOLDOUT", require_ci=True)
        else:
            quality.extend(self.pairs_of_quality("D/full/H0", cpu, cpu))
            passed = False
        return result(rows, quality, statuses, selected=chosen.name if passed else "H0",
                      candidate=chosen.name if chosen else None, holdout_gate=passed, timed_method="hybrid_graph")

    def d_parity(self):
        def check():
            with ExitStack() as stack:
                torch = self.embedding(stack, "B0", "D-parity")
                ort = self.embedding(stack, "B1", "D-parity")
                for row in tqdm(self.pilot, desc="D · CPU ONNX parity", unit="вопрос"):
                    qid = row["question_id"]
                    text = self.archive[0][qid]["text"] or row["question_en"]
                    left, right = torch.encode([text])[0], ort.encode([text])[0]
                    if np.linalg.norm(left - right) > 0.002 or float(left @ right) < 0.99999:
                        raise hw.Unsupported("CPU ONNX parity: cosine/L2 вне допуска")
            return {"status": "PASS"}

        self.checkpoint("validation", ("D", "B1-parity"), check)

    def d_pilot(self, retrieval, profile, timed_profile, questions):
        with ExitStack() as stack:
            complete = self.completed("D", "pilot", profile.name, questions)
            encoder, vector, translator, load = self.open_profile(stack, retrieval, profile, mt=complete is None)

            def measure(qid):
                started = perf_counter()
                mt = translator.translate(questions[qid])
                if mt["text"] is None:
                    context, timing = None, {}
                else:
                    state = retrieval.prepare(qid, mt["text"])
                    context, timing = retrieval.context(state, timed_profile)
                elapsed = perf_counter() - started
                parts = retrieval.runtime.timings.snapshot() if context is not None else {}
                embedding_seconds = parts.get("embeddings", {}).get("total_seconds", 0)
                vector_seconds = sum(parts.get(key, {}).get("total_seconds", 0)
                                     for key in ("dense", "linking_matrix"))
                observation = dict(timing, latency_seconds=elapsed if context is not None else None,
                                   attempt_seconds=elapsed, translation_seconds=mt["latency_seconds"],
                                   text=mt["text"], accepted=mt["accepted"], technical_seconds=mt["technical_seconds"],
                                   embedding_seconds=embedding_seconds, vector_seconds=vector_seconds,
                                   retrieval_other_seconds=max(0, timing.get("retrieval_seconds", 0)
                                                               - embedding_seconds - vector_seconds),
                                   context_ready=context is not None, e5=encoder.sessions.copy(),
                                   vector=vector.sessions.copy() if vector else {})
                refs = ret.window_references(context["windows"]) if context is not None else None
                return dict(observation, context_windows=refs)

            def cold():
                observation = measure(next(iter(questions)))
                # Подготавливаем сессии имени/контекста до warm измерений даже без упоминаний в первом запросе.
                if vector is not None:
                    warm_vector = np.zeros((1, retrieval.dense.shape[1]))
                    warm_vector[0, 0] = 1.0
                    vector.scores(retrieval.dense, warm_vector[0], "dense")
                    for name, matrix in zip(("entity-name", "entity-context"), retrieval.linker.vectors, strict=True):
                        vector.cosine(warm_vector, matrix, name)
                if profile.embedding != "B0" and not encoder.sessions:
                    encoder.encode([local.WARMUP])
                if profile.embedding == "B0":
                    encoder.prepare_torch()
                return dict(observation, **load, placement=translator.evidence, embedding_setup_seconds=encoder.setup_seconds,
                            setup_e5=encoder.sessions.copy(), setup_vector=vector.sessions.copy() if vector else {})

            rows = complete or self.collect("D", "pilot", profile.name, questions, measure, cold)
            evaluated = {}
            for row in tqdm(rows[1:], desc=f"{profile.name} · pilot quality", unit="вопрос"):
                qid, text = row["sample"], row["text"]
                restored = retrieval.restore_context(row["context_windows"]) if text is not None else None
                evaluated[qid] = self.quality_query(retrieval, (profile.embedding, profile.vector), qid, text,
                                                    contexts={timed_profile.method: restored})
            return rows, evaluated

    def open_profile(self, stack, retrieval, profile, *, mt=False):
        encoder = self.embedding(stack, profile.embedding, f"D-{profile.name}-embedding")
        vector = self.vector(stack, profile.vector, f"D-{profile.name}-vector") if profile.vector != "C0" else None
        translator, load = None, {}
        if mt:
            translator, load, _ = self.translation(stack, profile.translation, f"D-{profile.name}")
        retrieval.configure(encoder, vector)
        stack.callback(retrieval.configure, retrieval.embedding, None)
        return encoder, vector, translator, load

    def validate_profile(self, retrieval, profile):
        full = {row["question_id"]: row["question_ru"] for row in self.pairs}
        with ExitStack() as stack:
            self.open_profile(stack, retrieval, profile)
            translation = {}
            for qid in full:
                timed = self.store.get("measurements", ("D", "pilot", profile.name, "warm", qid))
                prior = self.store.get("measurements", ("A", "full", profile.translation, "warm", qid))
                if timed is not None or prior is not None:
                    translation[qid] = (timed if timed is not None else prior)["text"]
            translator = None

            def translate(qid):
                nonlocal translator
                if translator is None:
                    translator, _, _ = self.translation(stack, profile.translation, f"D-{profile.name}-quality")
                    translator.translate(local.WARMUP)
                return translator.translate(full[qid])["text"]

            out = {}
            for qid in tqdm(full, desc=f"{profile.name} · Corpus200", unit="вопрос"):
                if qid in translation:
                    text = translation[qid]
                else:
                    packet = self.checkpoint("translation", (profile.translation, qid, p.digest(full[qid])),
                                             lambda: dict(text=translate(qid)))
                    text = packet["text"]
                out[qid] = self.quality_query(retrieval, (profile.embedding, profile.vector), qid, text)
            return out
