"""Назначения, параметры и тарифы трёх моделей EXP-18."""

from collections import defaultdict
from random import Random


SEED = 20261203
MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b")
PROMPT_MODES = tuple(f"GROQ_TRANSLATION_P{i}" for i in range(1,4))
TARIFFS = {
    model: dict(input_per_million=inp, output_per_million=out, currency="USD",
                source=f"https://console.groq.com/docs/model/{model}", version="public-2026-12-14")
    for model,(inp,out) in zip(MODELS,(("0.17","0.36"),("0.33","0.71"),("0.80","4.00")),strict=True)
}


def generation(model):
    hidden = {"reasoning_format":"hidden"} if model == MODELS[2] else {"include_reasoning":False}
    return dict(temperature=0,top_p=1,max_completion_tokens=512,n=1,stream=False,reasoning_effort="low",**hidden)


def assignments(pairs):
    groups = defaultdict(list)
    for row in pairs:
        groups[row["question_type"]].append(row["question_id"])
    rng = Random(SEED)
    plan = []
    for category, ids in sorted(groups.items()):
        ids.sort()
        rng.shuffle(ids)
        for i,qid in enumerate(ids):
            for j,model in enumerate(MODELS):
                mode = PROMPT_MODES[(i+j)%len(MODELS)]
                plan.append(dict(question_id=qid,question_type=category,model_id=model,
                                 prompt_id=mode.rsplit("_",1)[1],mode=mode))
    return plan
