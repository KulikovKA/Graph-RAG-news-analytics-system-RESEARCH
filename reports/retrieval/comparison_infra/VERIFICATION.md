# COMP-RET-001 — инфраструктура и отдельная проверка

Запрос от 2026-12-03, проверка 2026-12-04. Полные вычислительные эксперименты
**NOT RUN**. Никаких измеренных улучшений Corpus200/500 эта поставка не заявляет.

Цепочка: COMP-RET-001 → [SPEC/DESIGN](../../../docs/architecture/COMP_RET_001.md)
→ существующий shared_concepts_v2_search / benchmark_3a5_9 →
src/cgraph/comparison + MAIN retrieval_primitives → fixture tests →
описанные ниже результаты → личный review оркестратора → отдельные ветки.

## Исходная фиксация и границы

- RESEARCH base: `4d4fbdc`, worktree `Graph-RAG-RESEARCH-comparison`.
- MAIN base: `87086e4`, worktree `Graph-RAG-MAIN-comparison`.
- MAIN опубликован и проверен через ls-remote: `7cd7465e24c628429778cea5c63df5fad7a24da5`.
- В обоих: `research/comparative-retrieval-infra`.
- Исходные checkout были dirty: их изменения не переносились и не коммитились.
- Корпусы, графы, активные DAG/SQLite/checkpoints, окружения и lock-файлы не менялись.
- Локальных тяжёлых моделей загружено 0, downloads 0, внешних LLM API calls 0,
  Neo4j reads/writes 0. MockTransport работает только внутри процесса pytest.
- Размеры — 300/500/500 и общий paired 500 **вместе с calibration**, согласно
  уточнению пользователя. E2E size=80 (допустимо 60–100), фиксируется в plan до результатов.

## Проверки и фактически полученная evidence

| Требование / риск | Реализация и проверка | Статус |
| --- | --- | --- |
| Пять методов; baseline isolation | CHANNELS, Baseline принимает query/text; ForbiddenGraph spy; graph против hybrid_graph выдаёт разные множества на fixture | PASS |
| Переиспользование утверждённого поиска | EntityLinkerV2, GraphRetriever FIFO, extract_evidence, rerank_paths C; граф не перестраивается | PASS на fixture; модели NOT RUN |
| Пять namespaces | Явное расширение allowlist четырьмя существующими Corpus500; одинаковый BFS/evidence для каждого namespace | PASS на fixture |
| Полные immutable snapshot pins | Существующие ragas_corpus validators; seals; CURRENT/payload/catalog/input SHA; новый output вне исходных папок | Проверен код; реальные корпуса NOT RUN |
| Original/paraphrase и source split | DSU по family и qrels source IDs; отсутствие overlap, отказ при одной компоненте; parent invariants | PASS на fixture |
| Paired на тех же PDF | Общие ID недостаточны: проверяется одинаковый paired input manifest SHA; regression разных PDF snapshots | PASS на fixture |
| Gold вне inference | Query DTO содержит только text; backend generation не получает reference; Judge получает его отдельно | PASS на fixture |
| Sweep и freeze | Короткий OFAT, max_trials, шаг 0.05, только calibration criterion; test требует frozen identity | PASS на fixture |
| Метрики и incomplete qrels | Ручные значения P/R/Hit/MRR/nDCG, AllRequired только multi-hop, empty/duplicates, unjudged/judged precision | PASS на fixture |
| Контекст и evidence | Общий tokenizer/budget, exact text slices, ограничения K; валидаторы исходной V2 одиночной тройки | PASS на fixture |
| Resume / drift / corruption | fsync+atomic replace+checksum+FileLock; имитация остановки, повтор без пересчёта; отклонение изменённого config и повреждённого checkpoint | PASS на fixture |
| Модели и память | Общий E5 cache; Qwen reuse через MAIN, E5 освобождается перед Qwen; файлы реранкера закрепляются полностью | Проверен код; реальный Qwen NOT RUN |
| Производительность | perf_counter; cache states отдельно, mixed latency N/A; sampled RSS процесса/потомков; logical reads; index time/bytes, graph payload bytes | PASS на fixture; online latency NOT RUN |
| Статистические сравнения | cluster bootstrap original-family, paired alignment; разные наборы отклоняются | PASS на fixture |
| Абляции | reranker off/on с прочими frozen параметрами; удаление графового канала Hybrid GraphRAG, nodes/edges=0 | PASS на fixture |
| E2E независим от retrieval | Заранее выбранный subset, enabled=false, API explicit flag, отдельные answers/judgments/quota/checkpoint | PASS на fixture |
| Квоты и usage | Настоящие Store/RateLimiter/Groq + httpx.MockTransport: один HTTP mock, повтор cache hit, лимит нового запроса, перезапуск с сохранёнными 5 input+2 output tokens | PASS на fixture |
| JSON/CSV/Markdown/PNG | export и e2e-report; графики создаются в tmp_path | PASS на fixture |
| MLflow privacy/resume | Fake SDK проверяет allowlist artifacts, отсутствие Gold/текстов, сохранение run_id, отказ при смене URI | PASS на fixture; живой MLflow NOT RUN |

Точные команды из RESEARCH worktree:

```powershell
python -m pytest tests/test_comparison_infra.py tests/test_graph_retrieval.py tests/test_retrieval_types.py tests/test_evidence_extraction.py tests/test_entity_linking_v2.py -q -rs
ruff check src/cgraph/comparison scripts/comparative_retrieval.py tests/test_comparison_infra.py --select E9,F
python -m compileall -q src/cgraph/comparison
python -X utf8 scripts/comparative_retrieval.py --help
git diff --check
```

Итоговый прогон: **136 passed, 1 skipped in 19.97s**. Единственный skip:
`tests/test_evidence_extraction.py:295`, `Local frozen snapshot not available`.
Это не пройденная проверка реального frozen snapshot. Ruff E9/F, compileall,
CLI help и diff whitespace — PASS.

Из MAIN worktree оркестратор повторил:

```powershell
python -m pytest tests/unit/test_retrieval_primitives.py tests/unit/test_retrieval_plan.py tests/unit/test_evidence_pack.py -q
ruff check src/app/services/retrieval_primitives.py src/app/services/rerank.py src/app/services/retrieval.py tests/unit/test_retrieval_primitives.py
git diff --check
```

**26 passed**, Ruff PASS. Product BM25 scores, обратные импорты TOKEN_RE/_terms,
RRF contribution и прежние интеграционные fixture-контракты сохранены.

## Отдельный REVIEW

Оркестратор сопоставил изменения с реальными payload/CURRENT/validation и
ragas_codex схемами, проверил все новые файлы и diff существующих компонентов.
Обнаруженные и исправленные дефекты: неверная историческая схема тройки в
первом fixture; смешение cache-hit/miss latency; недостаточная проверка общего
paired PDF manifest; импорт CLI без установленного пакета. Для них добавлены
regression tests. Нейронный scorer не выдаётся за проверенную model integration.

MAIN код делегирован одному исполнителю gpt-6.1-terra/high по требованию
MAIN AGENTS.md. Эксклюзивные файлы: retrieval_primitives, rerank, retrieval,
test_retrieval_primitives. Оркестратор лично повторил проверки и запросил
исправление повреждённых русских docstrings и TOKEN_RE backward export.
Исполнитель исправил их. Дополнительных review agents не было. Прямых
исправлений кода исполнителя оркестратором: 0.

## Graphify

Навигация сначала выполнена через graphify query в исходных репозиториях.
Копии локальных индексов и существующих corpus/model/cache exclusions перенесены
в отдельные worktree. Служебные Graphify outputs, как в исходных checkout,
остаются локальными untracked навигационными артефактами, не экспериментальными данными.

RESEARCH: `graphify update .` — PASS, AST-only, без LLM. Первый refresh:
9528 nodes, 19151 edges; query находит comparison/evaluate/run_e2e/stratified.
Финальный refresh после regression — PASS: 9533 nodes, 19156 edges, 281 communities.

MAIN: `graphify update .` — **FAIL**. Guard отказался терять 20 исторических
semantic nodes и сокращать индекс 7095→7091; их исходников нет в чистом worktree.
`--force` не применялся, старый локальный индекс сохранён. Это открытый blocker
обновления навигационного индекса MAIN, не повод менять corpus exclusions или Gold.

## Ограничения и следующие шаги

BLOCKED до реальных запусков: завершённый immutable Fulltext snapshot/pin,
готовые question exports нужных размеров, разметка fulltext_only, возможность
source-disjoint split на фактических вопросах, готовые опубликованные graph
generations и pinned локальные модели. Эти ресурсы не проверялись через
активную Neo4j или работающие DAG. Нет заявления, что сейчас их не существует:
это обязательные входы следующего preflight.

NOT RUN: реальные baseline indexes, calibration/test/E2E, cold online/Neo4j
latency, загрузка Qwen, ручная валидация Judge, live MLflow/server restart.
Размер графа означает bytes файловой проекции, а не объём Neo4j store.
Дополнительный reranker по умолчанию — детерминированный MAIN BM25; локальный
Qwen конфигурируется отдельно. C сохраняет исходный cap пяти путей.

Статистические выводы о превосходстве методов, новые графовые результаты,
продуктовые I-RES/I-OBS/RES-EVAL/EVAL-002 gates **не принимаются** по этим fixtures.
Следующий независимо выполнимый шаг: после завершения активных задач создать
новые seals/plan по [PowerShell-инструкции](../../../docs/COMPARATIVE_RETRIEVAL.md),
проверить фактические splits; затем отдельно разрешённый расчёт индексов.

Публикация: только перечисленные code/config/docs/tests, отдельные ветки двух
репозиториев. SHA опубликованных коммитов сообщаются пользователю после push;
собственный SHA определяется `git log -1 --format=%H` без самоссылочного изменения отчёта.
