"""Поддерживаемый переход файловых поколений Corpus200 между реализациями V2."""

from corpus500_compat import previous_runtime

LEGACY = {
    "shared_concepts_v2.py": "265af002f07fb3ef258b4282ae7a6e59d5c2c90f0f82ed9e144d995fec4047a0",
    "shared_concepts_v2_pipeline.py": "9f7ab5f77ac48950901e3e80b11f2caee5450e89b807f68d172ab70aa1ddb0f3",
}
OPTIMIZED = {
    "shared_concepts_v2.py": "eb288f8455f2f13b42eed16aadfbd6d94b66378949cafee35232a2fe6d0b6d2c",
    "shared_concepts_v2_pipeline.py": "aedd3153b7037d80a9befd3ae0ef4b4481911d48daf4c836e80a3383bfc007f9",
}


def compatible_source(parent, runtime, research_graph):
    if parent == runtime:
        return True
    if not research_graph:
        return False
    old = previous_runtime(runtime) if "corpus500_catalog_history.py" in runtime["code_sha256"] else None
    if old is not None:
        runtime = old
        if parent == runtime:
            return True
    parent_code = parent["code_sha256"]
    current_code = runtime["code_sha256"]
    return (LEGACY.items() <= parent_code.items() and OPTIMIZED.items() <= current_code.items()
            and parent | {"code_sha256": parent_code | OPTIMIZED} == runtime)
