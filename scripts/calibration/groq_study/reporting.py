"""Статистика, диагностика и графики EXP-18."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

import numpy as np

from calibration import ofat_report as report
from calibration.translation_study import core, reporting as multilingual
from . import controls, design, provider


PRIMARY = "all_required_evidence"


def paired(rows, meta, labels=provider.MODES):
    observed = {(row["question_id"],row["method"],row["mode"]): report.values(row) for row in rows}
    pairs = [*[(anchor, mode) for anchor in (controls.MARIAN_2,controls.MARIAN_4) for mode in labels],
             *combinations(labels,2)]
    result = []
    methods = sorted({row["method"] for row in rows})
    for group,(ids,inds,weights,components) in report.build_draws(meta).items():
        if not ids:
            continue
        for method in methods:
            for left,right in pairs:
                before = [observed[qid,method,left] for qid in ids]
                after = [observed[qid,method,right] for qid in ids]
                for metric in sorted(set().union(*before,*after)):
                    a,b = (np.asarray([row.get(metric,np.nan) for row in arr]) for arr in (before,after))
                    mask = np.isfinite(a)&np.isfinite(b)
                    diff = b-a
                    low,high = report.interval(weights,inds,diff,mask)
                    result.append(dict(method=method,mode=right,baseline=left,cohort=group,metric=metric,
                                       n=int(mask.sum()),components=components,
                                       delta=float(diff[mask].mean()) if mask.any() else None,
                                       ci_low=low,ci_high=high,exploratory=True))
    return result


def translation_metrics(translations, pairs, main, embeddings):
    source = {row["question_id"]:row for row in pairs}
    by_embedding = {(row["question_id"],row["mode"]):row for row in embeddings}
    records = []
    for row in translations:
        qid,mode = row["question_id"],row["mode"]
        ref = source[qid]["question_en"]
        out = row["translated_en"]
        formal = core.formal_scores(ref,out,main) if out is not None else {}
        records.append(dict(question_id=qid,mode=mode,question_type=source[qid]["question_type"],
                            model_id=row["model_id"],prompt_id=row["prompt_id"],
                            chrf=core.chrf(ref,out),exact_match=float(ref==out),
                            semantic_similarity=by_embedding.get((qid,mode),{}).get("cosine"),
                            terminology_formal=formal.get("abbreviations_formulas_formal"),
                            translation_success=float(out is not None),
                            validation_failure=float(row["status"]=="validation_rejected"),
                            api_failure=float(row["status"]=="api_error"),
                            truncation=float(row["status"]=="truncated"),
                            remaining_cyrillic=float(row["remaining_cyrillic"]),
                            potential_false_rejection=float(row["potential_false_rejection"]),
                            api_seconds=row["api_seconds"], estimated_cost_usd=row["estimated_cost_usd"],
                            quota_wait_seconds=row.get("quota_wait_seconds"),
                            cache_hit=row["cache_hit"],input_tokens=row["input_tokens"],
                            output_tokens=row["output_tokens"],reasoning_tokens=row["reasoning_tokens"],**formal))
    return records


def macro(summary):
    grouped = defaultdict(list)
    for row in summary:
        if row["metric"] == PRIMARY:
            grouped[row["mode"],row["group"]].append(row["mean"])
    baseline = {group:mean(values) for (mode,group),values in grouped.items() if mode == core.EN}
    return [dict(mode=mode,group=group,macro_are=mean(values),architectures=len(values),
                 delta_are=mean(values)-baseline[group],
                 retention=mean(values)/baseline[group] if baseline[group] else None)
            for (mode,group),values in grouped.items()]


def translation_aggregate(records, translations, pairs, meta, *, labels=provider.MODES):
    qs = {r["question_id"]:r["question_en"] for r in pairs}
    texts = {(r["question_id"],r["mode"]):r["translated_en"] for r in translations}
    out = []
    for mode in labels:
        for cohort in report.COHORTS:
            rows = [r for r in records if r["mode"] == mode and cohort in report.cohorts(meta[r["question_id"]])]
            if not rows:
                continue
            bundle = dict(mode=mode,group=cohort,n=len(rows),bleu=core.corpus_bleu(
                (qs[r["question_id"]],texts[r["question_id"],mode]) for r in rows))
            for field in ("chrf","semantic_similarity","translation_success","validation_failure","api_failure",
                          "truncation","remaining_cyrillic","potential_false_rejection","terminology_formal",
                          "names_entities_formal","numbers_formal","negation_formal","api_seconds","estimated_cost_usd",
                          "input_tokens","output_tokens","reasoning_tokens","quota_wait_seconds"):
                new_only = field in {"api_seconds","estimated_cost_usd","input_tokens","output_tokens",
                                     "reasoning_tokens","quota_wait_seconds"}
                values = [float(r[field]) for r in rows if r.get(field) is not None and
                          (not new_only or not r["cache_hit"])]
                bundle[field] = mean(values) if values else None
                bundle[field+"_n"] = len(values)
                if field=="api_seconds" and values:
                    bundle["api_p50_seconds"],bundle["api_p95_seconds"] = map(float,np.percentile(values,(50,95)))
            bundle["projected_300_translations_usd"] = (300*bundle["estimated_cost_usd"]
                                                       if bundle["estimated_cost_usd"] is not None else None)
            out.append(bundle)
    return out


def cells(rows,meta):
    baseline = {(row["question_id"],row["method"]):row["metrics"][PRIMARY]
                for row in rows if row["mode"] == core.EN}
    assigned = {(row["question_id"],row["method"],row["model_id"],row["prompt_id"]):row["metrics"][PRIMARY]
                for row in rows if row.get("model_id")}
    results = []
    for group,(ids,indices,weights,_) in report.build_draws(meta).items():
        if not ids:
            continue
        for model,prompt,method in sorted({key[2:]+(key[1],) for key in assigned}):
            scores = np.asarray([assigned.get((qid,method,model,prompt),np.nan) for qid in ids])
            ref = np.asarray([baseline[qid,method] for qid in ids])
            selected = np.isfinite(scores)
            if not selected.any():
                continue
            low,high = report.interval(weights,indices,scores,selected)
            delta_low,delta_high = report.interval(weights,indices,scores-ref,selected)
            are,en = float(scores[selected].mean()),float(ref[selected].mean())
            results.append(dict(model_id=model,prompt_id=prompt,method=method,group=group,n=int(selected.sum()),
                 are=are,ci_low=low,ci_high=high,control_are=en,delta_are=are-en,delta_ci_low=delta_low,
                 delta_ci_high=delta_high,retention=are/en if en else None))
    return results


def frontier(macros, translations, latency=None):
    quality = {(r["mode"],r["group"]):r["macro_are"] for r in macros}
    out = []
    for row in translations:
        if row["group"] != "multi_hop":
            continue
        for objective in ("api_seconds","estimated_cost_usd"):
            if row[objective] is not None:
                out.append(dict(mode=row["mode"],objective=objective,value=row[objective],
                                macro_are=quality[row["mode"],"multi_hop"]))
    for mode,value in (latency or {}).items():
        out.append(dict(mode=mode,objective="fresh_end_to_end_wall_seconds",value=value,
                        macro_are=quality[mode,"multi_hop"]))
    for row in out:
        row["pareto"] = not any(other["objective"]==row["objective"] and other["value"]<=row["value"]
                                and other["macro_are"]>=row["macro_are"] and
                                (other["value"]<row["value"] or other["macro_are"]>row["macro_are"])
                                for other in out)
    return out


def charts(folder, summary, metrics, errors, result, fronts, modes):
    import matplotlib.pyplot as plt
    written = multilingual.draw(folder, summary, [], [], modes)

    def plot(name, label, grouped):
        if not grouped:
            return
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for mode, value in grouped.items():
            ax.bar(mode, value)
        ax.set(ylabel=label)
        ax.tick_params(axis="x", rotation=24)
        ax.grid(axis="y", alpha=.25)
        written.extend(report.save_figure(folder,fig,name))

    for key in ("translation_success","api_seconds","estimated_cost_usd","bleu","chrf","semantic_similarity"):
        plot(key,key,{r["mode"]:r[key] for r in metrics if r["group"]=="multi_hop" and r[key] is not None})
    plot("translation_error_causes","Число запросов",Counter(r["status"] for r in errors if r["status"]!="ok"))
    for key in ("cosine","top20_jaccard"):
        values = defaultdict(list)
        for row in result["embedding_overlap"]:
            if row[key] is not None:
                values[row["mode"]].append(row[key])
        plot(key,key,{mode:mean(nums) for mode,nums in values.items()})
        if key == "cosine" and values:
            fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
            for mode, nums in values.items():
                ax.hist(nums,bins=20,alpha=.45,label=mode)
            ax.set(xlabel="Косинус E5",ylabel="Число вопросов")
            ax.legend(fontsize=7)
            written.extend(report.save_figure(folder,fig,"cosine_distribution"))
    for stage, field in (("mentions","entity_overlap"),("linked","entity_overlap"),("bfs_candidate_paths","path_overlap")):
        values = defaultdict(list)
        for row in result[field]:
            if row["stage"]==stage and row["jaccard"] is not None:
                values[row["mode"]].append(row["jaccard"])
        plot(stage+"_overlap","Jaccard",{mode:mean(nums) for mode,nums in values.items()})
    question_are = defaultdict(list)
    for row in result["rows"]:
        question_are[row["question_id"],row["mode"]].append(row["metrics"][PRIMARY])
    points = [row for row in result["embedding_overlap"] if row["cosine"] is not None]
    if points:
        fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
        for mode in modes:
            rows = [row for row in points if row["mode"]==mode]
            if rows:
                ax.scatter([row["cosine"] for row in rows],
                           [mean(question_are[row["question_id"],mode]) for row in rows],alpha=.35,label=mode)
        ax.set(xlabel="Косинус E5",ylabel="ARE по архитектурам на вопросе")
        ax.legend(fontsize=7)
        written.extend(report.save_figure(folder,fig,"are_by_cosine"))
    observed_wall = defaultdict(list)
    for row in summary:
        if row["metric"] == "fresh_end_to_end_wall_seconds" and row["group"] == "multi_hop":
            if row["mean"] is not None:
                observed_wall[row["mode"]].append(row["mean"])
    plot("fresh_end_to_end","От запроса до контекста, с",{mode:mean(nums) for mode,nums in observed_wall.items()})
    for label in sorted({row["objective"] for row in fronts}):
        fig, ax = plt.subplots(figsize=(7,4),layout="constrained")
        for row in fronts:
            if row["objective"] != label:
                continue
            ax.scatter(row["value"],row["macro_are"])
            ax.annotate(row["mode"].rsplit("_",1)[-1],(row["value"],row["macro_are"]))
        ax.set(xlabel=label,ylabel="Средний multi-hop ARE")
        written.extend(report.save_figure(folder,fig,"pareto_"+label))
    return written


def export(folder, manifest, result, translations, meta, timings, pairs, main, marian):
    from .runner import MODES
    from .provider import main_modules

    cfg = dict(experiment="EXP-18",spec=dict(modes=MODES),profiles=manifest["profiles"])
    summary, differences = multilingual.architecture_summary(cfg,result["rows"],meta)
    limit_frequencies = multilingual.limit_frequencies(cfg,multilingual.paired_values(cfg,result["rows"],meta),meta)
    successful = defaultdict(list)
    for row in result["rows"]:
        for group in report.cohorts(meta[row["question_id"]]):
            key = row["method"], row["mode"], group
            if row["mode"] in provider.MODES and row["status"] != "translation_failed":
                successful[key].append(row["metrics"][PRIMARY])
    for row in summary:
        if row["metric"] == PRIMARY and row["mode"] in provider.MODES:
            values = successful[row["method"],row["mode"],row["group"]]
            row.update(successful_n=len(values),successful_are=mean(values) if values else None)
    differences.extend(paired(result["rows"],meta))
    model_modes = (*controls.BASELINES,*design.MODELS)
    model_rows = [dict(row,mode=row.get("model_id") or row["mode"]) for row in result["rows"]]
    model_cfg = dict(cfg,spec=dict(modes=model_modes))
    model_summary,model_pairs = multilingual.architecture_summary(model_cfg,model_rows,meta)
    model_pairs.extend(paired(model_rows,meta,design.MODELS))
    model_cells = cells(result["rows"],meta)
    macro_rows = macro(summary)
    _,_,translation,_ = main_modules(main)
    tr_metrics = translation_metrics(translations,pairs,translation,result["embedding_overlap"])
    tr_summary = translation_aggregate(tr_metrics,translations,pairs,meta)
    model_translation = translation_aggregate(
        [dict(row,mode=row["model_id"]) for row in tr_metrics],
        [dict(row,mode=row["model_id"]) for row in translations],pairs,meta,labels=design.MODELS)
    cell_labels = tuple(f"{model} · {prompt}" for model in design.MODELS for prompt in ("P1","P2","P3"))
    cell_translation = translation_aggregate(
        [dict(row,mode=f"{row['model_id']} · {row['prompt_id']}") for row in tr_metrics],
        [dict(row,mode=f"{row['model_id']} · {row['prompt_id']}") for row in translations],
        pairs,meta,labels=cell_labels)
    measured = defaultdict(list)
    for row in summary:
        if (row["metric"] == "fresh_end_to_end_wall_seconds" and row["group"] == "multi_hop"
                and row["mean"] is not None):
            measured[row["mode"]].append(row["mean"])
    fronts = frontier(macro_rows,tr_summary,{mode:mean(values) for mode,values in measured.items()})
    ledger = report.sealed(folder/"api_usage.json")
    costs = dict(**{key:ledger[key] for key in ("requests","reserved_tokens","known_input_tokens","known_output_tokens",
                                                "known_estimated_cost","unknown_usage_attempts","reserved_cost")},
                 actual_invoice_usd=None,
                 estimated_total_usd=None if ledger["unknown_usage_attempts"] else ledger["known_estimated_cost"],
                 currency="USD",tariff=design.TARIFFS, per_prompt_estimates=tr_summary,
                 per_model_estimates=model_translation,
                 observed_reasoning_tokens=sum(r["reasoning_tokens"] or 0 for r in translations if not r["cache_hit"]),
                 responses_with_reasoning_tokens=sum(r["reasoning_tokens"] is not None for r in translations
                                                     if not r["cache_hit"]),
                 rate_limit_errors=sum(r["rate_limit_errors"] for r in translations if not r["cache_hit"]),
                 retries=sum(r["retries"] for r in translations if not r["cache_hit"]))
    report.save_json(folder/"costs.json",costs)
    timings["marian_published_translation"] = {}
    for mode in (controls.MARIAN_2,controls.MARIAN_4):
        values = [row["translation_latency"] for (_,label),row in marian.items()
                  if label == mode and row["translation_latency"] is not None]
        if values:
            p50,p95 = map(float,np.percentile(values,(50,95)))
            timings["marian_published_translation"][mode] = dict(
                mean=mean(values),p50=p50,p95=p95,n=len(values),source="COMP-RET-007 local CPU stages")
    report.save_json(folder/"timings.json",timings)
    report.save_json(folder/"summary.json",dict(experiment="EXP-18",independent_holdout=False,exploratory=True,
                                                bootstrap=dict(samples=2000,seed=20261203,confidence=.95,unit="source_component"),
                                                summary=summary,macro=macro_rows,translations=tr_summary,
                                                model_summary=model_summary,model_macro=macro(model_summary),
                                                model_comparisons=model_pairs,model_prompt_cells=model_cells,
                                                translations_by_model=model_translation,translations_by_cell=cell_translation,
                                                comparisons=differences,pareto=fronts))
    flat = [dict(question_id=row["question_id"],method=row["method"],mode=row["mode"],status=row["status"],
                 error_code=row["error_code"],published_control=row["mode"] in controls.BASELINES,
                 model_id=row.get("model_id"),prompt_id=row.get("prompt_id"),
                 **row["metrics"],**{k:v for k,v in row["timing"].items() if k not in row["metrics"]})
            for row in result["rows"]]
    diagnostics = [dict(question_id=row["question_id"],method=row["method"],mode=row["mode"],
                        model_id=row.get("model_id"),prompt_id=row.get("prompt_id"),
                        **row["diagnostics"],**stage) for row in result["rows"] for stage in row["stages"] or [{}]]
    for filename, rows, columns in (
            ("per_question_metrics.csv",flat,None),("diagnostics.csv",diagnostics,None),
            ("embedding_overlap.csv",result["embedding_overlap"],None),
            ("entity_overlap.csv",result["entity_overlap"],None),("path_overlap.csv",result["path_overlap"],None),
            ("translation_metrics.csv",tr_metrics,None),("summary.csv",summary,None),
            ("model_summary.csv",model_summary,None),("model_pairwise.csv",model_pairs,None),
            ("model_prompt_cells.csv",model_cells,None),("model_prompt_translation.csv",cell_translation,None),
            ("limit_frequencies.csv",limit_frequencies,None),
            ("pairwise_statistics.csv",differences,None),("pareto.csv",fronts,["mode","objective","value","macro_are","pareto"])):
        report.write_csv(folder/filename,rows,columns)
    report.write_csv(folder/"translation_errors.csv",[
        dict(question_id=r["question_id"],mode=r["mode"],model_id=r["model_id"],prompt_id=r["prompt_id"],
             status=r["status"],finish_reason=r["finish_reason"],
             remaining_cyrillic=r["remaining_cyrillic"],potential_false_rejection=r["potential_false_rejection"],
             semantic_review_status="unreviewed") for r in translations])
    rendered = charts(folder,summary,tr_summary,translations,result,fronts,MODES)
    rendered.extend("by_model/"+path for path in charts(folder/"by_model",model_summary,model_translation,translations,
                    dict(rows=model_rows,embedding_overlap=[],entity_overlap=[],path_overlap=[]),[],model_modes))
    text = ["# COMP-RET-008 · Groq RU → EN","",
            "Оценка на калибровочных вопросах. Ошибки перевода остаются в знаменателе ARE.",
            "Latin square, 100 назначенных вопросов на ячейку. Каждая ячейка сравнивается с EN на тех же вопросах.",
            "В отчёте по моделям отдельно показан GPT-OSS-20B, выбранный для Analyst.",
            "Сводный ARE — равновзвешенное среднее по архитектурам. Bootstrap-интервалы exploratory.",
            "Вероятные ложные отклонения ХОБЛ → COPD показаны отдельно. Формальные метрики не проверяют смысл.",
            "Фактические счета отсутствуют. Стоимость оценена по публичному тарифу и доступным токенам.",
            "Пользователь выбирает профиль переводчика. Retention 95% служит ориентиром.",
            "", "- [Итоги](summary.csv)", "- [Парные сравнения](pairwise_statistics.csv)",
            "- [Стоимость](costs.json)", "- [Ошибки](translation_errors.csv)", "- [Overlap](embedding_overlap.csv)",""]
    text.extend(f"- [{name}]({name})" for name in rendered if name.endswith(".png"))
    report.atomic_bytes(folder/"README.md",("\n".join(text)+"\n").encode())
