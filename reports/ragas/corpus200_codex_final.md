# Corpus200 Codex testset

The Corpus200 run completed 300 questions using RAGAS-inspired testset generation with direct Codex generation. It includes 25 inherited questions, preserved byte for byte in the local checkpoint, and 275 verified new questions.

| Category | Originals | Paraphrases |
| --- | ---: | ---: |
| single_hop_specific | 53 | 22 |
| multi_hop_specific | 84 | 36 |
| multi_hop_abstract | 73 | 32 |

The 210 originals cover 127 of 200 source documents. Codex accepted 275 of 385 processed scenarios. All 50 new pilot questions passed the pilot gate. Generation and review used zero external LLM requests.

The [published index](corpus200_codex_300.jsonl) contains all 300 questions and reference answers together with their document IDs and paraphrase links. Its SHA-256 is `39edd75b34df754fa50bbb0b483d30eef2c99189e5abb17e149f5aadf53f2289`. The [interim 289-question index](corpus200_codex_289.jsonl) is included in full, with identical records.

The local output directory `artifacts/corpus200_ragas_codex_v2_300` contains the complete JSONL and CSV testset, including source contexts, quotes, offsets, review records, and coverage by document. Local verification passed exact quotas, inherited-record preservation, both-source review, paraphrase alignment, lexical and E5 duplicate checks, SQLite integrity, and JSONL/CSV round-trip checks. The verification command is `artifacts/.venv-corpus200-ragas/Scripts/python.exe -X utf8 artifacts/corpus200_ragas_codex_v2_300/verify_testset.py --final`.

Frozen corpus SHA-256 `4b0ab73f3b4762e7f21b593d5f71faff99aaf29a28c72b7a1706c0bf9dd492a7`. Frozen RAGAS graph SHA-256 `da9f6417ffcbfd3b95e74470ef054b19a95d8ef812e9657e15f9c38d42998c1e`. E5 revision `ffb93f3bd4047442299a41ebb6fa998a38507c52`. Retrieval quality was not measured. See the [experiment protocol](../../docs/RAGAS_CODEX.md).
