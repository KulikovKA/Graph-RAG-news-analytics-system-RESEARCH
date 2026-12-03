"""Переиспользование изолированного MAIN Qwen; только локальные pinned weights."""

import asyncio
from pathlib import Path
import sys

from .storage import file_sha


def scorer(recipe, main_root, primitives, encoder, cache):
    if recipe["kind"] == "bm25":
        return primitives.lexical_scores
    if recipe["kind"] != "qwen-local":
        raise ValueError("Неизвестный reranker recipe")
    root = Path(main_root).resolve()
    model = Path(recipe["model_root"]).resolve()
    pins = recipe["files_sha256"]
    if not {"config.json", "tokenizer.json"} <= pins.keys() or not any(name.endswith(".safetensors") for name in pins):
        raise ValueError("Реранкер требует pins конфигурации, tokenizer и весов")
    actual = {str(p.relative_to(model)).replace("\\", "/") for p in model.rglob("*") if p.is_file()}
    if actual != set(pins):
        raise ValueError("Не все локальные файлы реранкера закреплены")
    for name, pin in pins.items():
        path = (model / name).resolve()
        if not path.is_relative_to(model) or file_sha(path) != pin:
            raise ValueError("Изменился локальный реранкер")
    sys.path.insert(0, str(root / "src"))
    from app.integrations import reranker_local
    if Path(reranker_local.__file__).resolve() != root / "src/app/integrations/reranker_local.py":
        raise ValueError("Импортирован другой MAIN checkout")
    identity = dict(recipe=recipe, implementation=file_sha(reranker_local.__file__))

    def score(query, documents):
        if not documents:
            return []
        async def compute():
            if not encoder.allow_models:
                raise ValueError("Нейронный reranker требует --allow-local-models")
            encoder.release()
            local = reranker_local.LocalQwenReranker(model_id=recipe["model_id"], model_path=model,
                                                    max_length=recipe.get("max_length", 1024))
            try:
                return await local.score(model_id=recipe["model_id"], query=query, documents=documents,
                                         timeout=recipe.get("timeout_seconds", 120), cancel=None)
            finally:
                await local.close()
        return cache.get("reranker", [identity, query, documents], lambda: asyncio.run(compute()))[0]
    return score
