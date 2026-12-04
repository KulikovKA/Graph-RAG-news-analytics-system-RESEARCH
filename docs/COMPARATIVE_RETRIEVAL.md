# COMP-RET-001: запуск сравнительных экспериментов

Поставка — инфраструктура; полные эксперименты не запускались. Протокол:
[COMP_RET_001](architecture/COMP_RET_001.md). Проверки:
[VERIFICATION](../reports/retrieval/comparison_infra/VERIFICATION.md).
Используются отдельные ветки `research/comparative-retrieval-infra` в MAIN и
RESEARCH. Исходные DAG, checkpoints вопросов, `.env`, окружения и lock-файлы
не меняются. Запуски ниже предназначены **для времени после завершения активных
тяжёлых задач**, когда владелец решит начать вычисления.

## Контракты и методы

| Метод | Доступные каналы | Реализация |
| --- | --- | --- |
| BM25 | текстовые chunks | существующий MAIN lexical_scores, k1=1.2, b=0.75 |
| Dense | локальные vectors текста | E5Encoder RESEARCH, masked mean, L2, cosine |
| Hybrid | BM25 + Dense | document-level weighted RRF MAIN |
| GraphRAG | только граф | существующие EntityLinkerV2, FIFO GraphRetriever, extract_evidence, rerank_paths C |
| Hybrid GraphRAG | граф + Dense | тот же графовый поиск + отдельный dense канал, document RRF |

Общий дополнительный reranker — MAIN BM25 либо локальный Qwen из MAIN.
Флаг `reranker` включает этот дополнительный head для любого метода; штатный
path ranker C внутри GraphRAG остаётся частью утверждённого поиска. C допускает
максимум 5 путей: K=20 не обещает 20 графовых документов. Это ограничение явно
сохраняется, а не обходится заменой утверждённого алгоритма.

Dense использует тот же симметричный `query: ` recipe, что существующие векторы
проекта; это не passage/query E5 variant. Векторы fulltext считаются по chunks,
не по обрезанному первому abstract. BM25 — существующий сканирующий CPU scorer;
его индекс представляет закреплённые текстовые chunks, без отдельной поисковой БД.
Для всех методов исходный текст один, chunk budget общий, итоговый context budget
4096 токенов одного pinned tokenizer. RRF объединяет уникальные document ID,
выбирая первый chunk лучшего канала; текстовые окна сохраняют точные offsets.

Метрики считаются по уникальным документам **в фактически упакованном контексте**.
При нехватке бюджета выдача может быть короче K. Precision делится на K.
Неполная разметка явно помечается: qrels_complete=false по умолчанию;
known-relevance recall, judged precision и unjudged fraction публикуются вместе.
Отсутствие источника в qrels не считается доказательством нерелевантности.

## Снимки пяти корпусов

| Корпус | Размер вопросов calibration+test | Namespace | Вход seal-corpus |
| --- | ---: | --- | --- |
| Corpus200 | 300 | relex_corpus100_shared_concepts_v2 | папка documents.jsonl |
| Corpus500-Random | 500 | corpus500_random | родитель run из corpus500_graph_inputs.json |
| Corpus500-Balanced | 500 | corpus500_balanced | тот же родитель run |
| Corpus500-Abstract-Paired | общий 500 | corpus500_paired_abstract | готовая paired KG input папка manifest.json + pairs/ |
| Corpus500-FullText-Paired | тот же 500 | corpus500_paired_fulltext | та же paired KG input папка |

`config/comparison/corpora.json` переиспользует закреплённые SHA Random/Balanced
и Corpus200. Paired manifest SHA задаётся после готовности; null означает
«ещё не закреплён», а не разрешение пропустить проверку. Существующий
ragas_corpus.py проверяет полные 500 пар, PDF SHA/лицензии и provenance.
Нельзя передавать активную промежуточную папку Fulltext или smoke-данные.

Графовый seal читает готовые CURRENT, validation, verification, inputs,
payload и каталожные файлы. Нужна отдельная неизменяемая копия **опубликованной
полной генерации**. Снимок обязан содержать ровно документы baseline и те же
тексты. Файлы графа не переписываются. Neo4j не используется.

## Подготовка в PowerShell

Python 3.11 с уже установленными numpy, tqdm, psutil, filelock, pytest,
matplotlib, tokenizers и нужными локальными model extras. Для MLflow нужен
установленный SDK, для будущего E2E — существующие httpx/tiktoken.
В этой поставке установка зависимостей и `uv sync` не выполнялись.

```powershell
$Research = 'C:\Users\Kirill\Desktop\Graph-RAG-RESEARCH-comparison'
$Main = 'C:\Users\Kirill\Desktop\Graph-RAG-MAIN-comparison'
Set-Location $Research
$Py = (Get-Command python).Source
$env:PYTHONUTF8 = '1'
$Config = Join-Path $Research 'config/comparison/experiment.json'
$Run = Join-Path $Research 'artifacts/comparison/COMP-RET-001-Corpus200-v1'
New-Item -ItemType Directory -Force -Path $Run | Out-Null
function Invoke-Comparison {
    & $Py -X utf8 scripts/comparative_retrieval.py @args
    if ($LASTEXITCODE -ne 0) { throw "COMP-RET-001: exit $LASTEXITCODE" }
}
Invoke-Comparison --help

$Corpus = Join-Path $Run 'corpus.json'
$Plan = Join-Path $Run 'plan.json'
$Graph = Join-Path $Run 'graph.json'
$Recipe = Join-Path $Run 'embedding.json'
$Features = Join-Path $Run 'features.json'
$Index = Join-Path $Run 'baseline-index.json'
$Cache = Join-Path $Run 'cache'
$Frozen = Join-Path $Run 'frozen.json'

# Только готовые входы, не активный checkpoint генератора.
$Input = Read-Host 'Абсолютный путь к неизменной папке Corpus200 с documents.jsonl'
$Questions = Read-Host 'Абсолютный путь к готовому экспорту ragas_codex JSON/JSONL'
$GraphRoot = Read-Host 'Абсолютный путь к копии готовой папки графа с CURRENT.json'
$E5 = 'C:\Users\Kirill\Desktop\embedding-models\intfloat__e5-small-v2'
$Ner = Read-Host 'Абсолютный путь к существующим pinned весам GLiNER25'

Invoke-Comparison seal-corpus --corpus Corpus200 --input-root $Input --output $Corpus
Invoke-Comparison pin-model --model-root $E5 --output $Recipe
Invoke-Comparison seal-graph --corpus-seal $Corpus --graph-root $GraphRoot --output $Graph
Invoke-Comparison plan --corpus-seal $Corpus --questions $Questions --config $Config --output $Plan
```

Для проверенного Corpus200 полный ручной запуск из этого worktree:

```powershell
powershell.exe -NoProfile -File .\scripts\run_comp_ret_001_corpus200.ps1
```

Скрипт находит штатные локальные входы, подготавливает отсутствующие артефакты и
продолжает calibration из того же каталога при повторном запуске. `-PrepareOnly`
ограничивает запуск подготовкой. `-Smoke` использует отдельный каталог и только
базовый профиль на calibration. `-StopAfter N` приостанавливает запуск после N
новых checkpoint, код выхода 75. После этого повторите команду без `-StopAfter`.

Чтобы продолжить остановленную последовательную калибровку в четыре воркера:

```powershell
.\scripts\run_comp_ret_001_corpus200.ps1 -Workers 4 -ReuseSequential
```

Остановите исходный процесс до запуска. Новый run `calibration-4workers` проверяет
совместимость manifest и переносит завершённые checkpoint. Graph replay и CPU E5
общие для всех четырёх потоков. Инференс E5 выполняется последовательно внутри
процесса. Latency и пиковый RSS процесса выводятся отдельно для каждого числа
воркеров, качество агрегируется по всем оценкам. Четыре воркера используются
только при калибровке с BM25-реранкером.

Проверено на Corpus200: совместимы все 570 checkpoint остановленного запуска.
Smoke на четырёх воркерах выполнил 15 оценок на пяти методах. Целевой набор
`tests/test_comparison_infra.py` прошёл 25 тестов, включая проверку одновременного
исполнения четырёх задач, импорта checkpoint и раздельных замеров ресурсов.

`plan` выбирает ровно 300/500 вопросов полными original-family, затем разделяет
связные компоненты общих источников и original/paraphrase. Test по умолчанию
70%. Для 300 вопросов Corpus200 обязательны ровно 90 calibration и 210 test.
Для остальных корпусов фактическая доля зависит от компонент. Размеры
относятся ко **всему** набору, не только test. Если точный размер нельзя набрать
без разрыва family, источники связывают весь набор либо test меньше E2E size,
выдаётся ошибка. Нельзя исправлять её переносом Gold между split.

При создании plan до любых retrieval результатов фиксируется E2E size=80;
`e2e_questions` допускает 60–100. Стратификация: question_type × variant ×
answer_scope, пропорциональное распределение с детерминированным округлением.
Изменение размера требует нового config/plan/experiment ID.

Для Random/Balanced используйте новый `$Run` и команды:

```powershell
$Input500 = Read-Host 'Родитель папки run 6c9c88c39fee9e81d86ec4200fc08b9e0e5e0c647aa58003b6b6b0c94bdbf27c'
Invoke-Comparison seal-corpus --corpus Corpus500-Random --input-root $Input500 --output $Corpus
# В отдельном Run для Balanced:
Invoke-Comparison seal-corpus --corpus Corpus500-Balanced --input-root $Input500 --output $Corpus
```

Для paired оба seal создаются из одной готовой папки, но с разными именами:

```powershell
$PairInput = Read-Host 'Папка полного готового paired KG input manifest.json + pairs'
$PairPin = (Get-FileHash -Algorithm SHA256 (Join-Path $PairInput 'manifest.json')).Hash.ToLowerInvariant()
Invoke-Comparison seal-corpus --corpus Corpus500-Abstract-Paired --input-root $PairInput --input-sha256 $PairPin --output "$Run/paired-abstract.json"
Invoke-Comparison seal-corpus --corpus Corpus500-FullText-Paired --input-root $PairInput --input-sha256 $PairPin --output "$Run/paired-fulltext.json"
```

Проверьте `$PairPin` по журналу завершённого DAG. Один plan создаётся по полным
текстам и одному общему question export; **этот же plan** используется в Abstract
и Fulltext. Эталонные offsets валидируются по source fulltext seal до переноса.
Fulltext-only помечается полем `answer_scope: "fulltext_only"` в копии экспорта
после проверки evidence. Это не выводится автоматически из совпадения ID:
нужна предметная разметка доступности ответа в abstract/fulltext.

## 1. Калибровка и 2. baseline-индексы

Индексы нужны до калибровки. GLiNER и E5 запускаются **разными командами**,
поэтому одновременно не остаются в памяти. Без флага allow-local-models
cache miss останавливает исполнение. Ни одна команда не скачивает веса.

```powershell
# ПРЕДУПРЕЖДЕНИЕ: ЛОКАЛЬНЫЕ МОДЕЛИ И ИНДЕКСАЦИЯ; ВЫПОЛНЯТЬ ПОЗЖЕ.
Invoke-Comparison features --phase calibration --plan $Plan --model-root $Ner --cache $Cache --output $Features --allow-local-models
Invoke-Comparison index --corpus-seal $Corpus --recipe $Recipe --cache $Cache --config $Config --output $Index --allow-local-models

$Common = @('--corpus-seal', $Corpus, '--plan', $Plan, '--index', $Index,
    '--main-root', $Main, '--recipe', $Recipe, '--cache', $Cache, '--config', $Config,
    '--graph-seal', $Graph, '--features', $Features)
Invoke-Comparison run @Common --phase calibration --output "$Run/calibration" --allow-local-models
Invoke-Comparison freeze --calibration "$Run/calibration" --output $Frozen
```

Sweep — OFAT относительно предыдущего профиля, без декартова произведения;
на метод допускается не более max_trials=48. Косинус 0.70…0.90 с шагом 0.05,
seeds 5/10/20 на mention (общий cap 32), BFS 3/5, neighbors 25/50,
edges 500/1000, candidates 100/200, relevance gate off/0.80, Top-K 5/10/20,
RRF k=20/60, веса первого канала 0.5/1/2, дополнительный reranker off/on.
Максимальные K=1,3 также считаются по каждой выдаче. EC/CC/EE не меняются.

`freeze` выбирает отдельного финалиста каждого метода только по answerable
calibration nDCG@10. Tie-break: без дополнительного reranker, меньший candidate
budget, затем hash. OFAT может пропустить взаимодействия параметров — это
ограничение дизайна. Финалисты становятся неизменны до test.

Для Qwen задайте в отдельной копии experiment.json `reranker_recipe`:
kind=qwen-local, model_id, model_root, files_sha256 (все локальные файлы),
max_length=1024, timeout_seconds=120. Это существующий MAIN LocalQwenReranker,
без новой реализации нейросети. E5 освобождается перед Qwen; дочерний Qwen
закрывается до последующих E5 запросов. Scores кешируются по query/text/recipe.
Этот необязательный model path проверен только mocked/unit контрактами,
нейронный прогон NOT RUN. По умолчанию действует рабочий детерминированный BM25 head.

## 3. Итоговый retrieval, абляции, paired

```powershell
$TestFeatures = Join-Path $Run 'features-test.json'
Invoke-Comparison features --phase test --plan $Plan --model-root $Ner --cache $Cache --output $TestFeatures --allow-local-models
$TestCommon = $Common.Clone()
$TestCommon[$TestCommon.Length - 1] = $TestFeatures
Invoke-Comparison run @TestCommon --phase test --frozen $Frozen --output "$Run/test" --allow-local-models
Invoke-Comparison run @TestCommon --phase ablation --frozen $Frozen --output "$Run/ablation" --allow-local-models
Invoke-Comparison report --run "$Run/test"
Invoke-Comparison report --run "$Run/ablation"
```

Retrieval считает всю test-часть. В ablation остальные параметры финалиста
сохраняются: reranker off/on и Hybrid GraphRAG без графового канала. Метрики
single/multi-hop, original/paraphrase, shared/fulltext_only выведены отдельно.
Abstract/fulltext_only — отдельная диагностическая unanswerable группа,
в основные answerable агрегаты и calibration выбор не входит.

Для paired после двух test runs на одном plan:

```powershell
$AbstractTest = Read-Host 'Папка завершённого Abstract test run'
$FulltextTest = Read-Host 'Папка завершённого Fulltext test run'
Invoke-Comparison paired --left $AbstractTest --right $FulltextTest --paired-views --output "$Run/paired-deltas.json"
```

Тексты вопросов, qrels, family, split и context budget должны совпадать.
Для Random/Balanced с разными вопросами парный тест запрещён: сравнивайте
описательные агрегаты вместе с распределениями типов, тематик и доступностью
разметки. Разность разных наборов не устанавливает причинный эффект балансировки.

## 4. Возобновление

Повторите **точно ту же** команду `run`/`e2e` с тем же output. Никакой флаг
resume не нужен. Checksummed записи создаются через fsync + atomic replace;
FileLock исключает двух писателей. Завершённые jobs не выполняются повторно.
Для embeddings, query features и scores существуют content-addressed кеши.
Несовместимые code SHA, MAIN, package versions, модели, tokenizer, snapshots,
question plan, profile или budgets дают явный отказ. Не удаляйте manifest ради
resume: новый эксперимент должен получить новый output.

Индекс создаётся атомарно; после остановки его можно пересоздать в новый output
с уже заполненным embedding cache. Source seal/plan/frozen не перезаписываются.
Временные файлы после жёсткого отключения могут остаться, но не читаются как
готовые checkpoints. Нельзя указывать output внутри исходных checkpoints.

## Отдельный End-to-End этап

`config/comparison/generation.json` поставляется с enabled=false. Retrieval не
импортирует и не вызывает генератор. E2E читает только зафиксированные test
контексты по заранее выбранным 60–100 ID, одинаковым для пяти методов.
Общие model/revision, seed, temperature=0, prompt, output limit и context budget.
Gold появляется только в последующем Judge запросе, не в генерации/retrieval.

После отдельного решения начать API-оценку сделайте копию generation.json,
зафиксируйте фактическую model revision/fingerprint, установите enabled=true
и проверьте квоты организации. Начальные значения — параметры примера,
не утверждение о текущих лимитах провайдера. Требуется уже кешированная
tiktoken encoding; ключ берётся только из GROQ_API_KEY в защищённом окружении.

```powershell
$Generation = Read-Host 'Путь к проверенной копии generation.json с закреплённой моделью'
Invoke-Comparison e2e --retrieval-run "$Run/test" --config $Generation --output "$Run/e2e" --allow-api
# Та же команда возобновляет E2E после дневного лимита/остановки.
Invoke-Comparison e2e-report --run "$Run/e2e"
```

Используются существующие Store/RateLimiter/Groq из corpus200_ragas_api.py,
но новая `e2e/api.sqlite3`, не активная БД генерации вопросов. Сохраняются
RPM/TPM/RPD/TPD, общий request/token budget, provider headers, actual usage,
резервы неопределённых/прерванных запросов и кеш ответов. При неизвестном
daily reset процесс останавливается; время не угадывается. Cache hit не
расходует новый запрос. При смене доступного provider fingerprint run отклоняется.
Если fingerprint не предоставлен, это NOT_AVAILABLE, а не доказанная immutable
версия модели. Точная стоимость не вычисляется без закреплённого тарифа.

Judge метрики Faithfulness, Answer Relevancy, Answer Correctness реализованы
как отдельно версионированный rubric LLM-as-Judge (comp-judge-1). Это не
эквивалент библиотеки RAGAS. Нужны последующая ручная калибровка Judge и отчёт
об ошибках оценщика; fixture не устанавливает их научную достоверность.

## 5. Таблицы/графики и 6. MLflow

```powershell
Invoke-Comparison report --run "$Run/test"
Invoke-Comparison e2e-report --run "$Run/e2e"
Invoke-Item "$Run/test/SUMMARY.md"
Invoke-Item "$Run/test/quality_performance.png"

$Tracking = 'http://127.0.0.1:5000'
Invoke-Comparison mlflow --run "$Run/test" --uri $Tracking
Invoke-Comparison e2e-mlflow --run "$Run/e2e" --uri $Tracking
Start-Process $Tracking
```

Используйте уже работающий общий MAIN MLflow из docs/TRACKING.md; эти команды
не поднимают Docker и не трогают Airflow. Experiments — retrieval_quality и
llm_as_judge. Повтор отправки использует сохранённый run_id. При недоступном
сервере локальные результаты остаются; повторите mlflow команду позже.
SDK нужен только для отправки. Отправляются параметры, hashes и числовые
агрегаты/таблицы/графики, без текстов корпуса, ответов, Gold и ключей API.

Артефакты retrieval: manifest.json, checkpoints/*.json, complete.json,
per_question.json/CSV, summary.json, paired.json, SUMMARY.md,
quality_performance.png; ablation дополнительно `ablations.json`.
E2E: answers/, judgments/,
results.json, quota.json, metrics.csv, summary.json, SUMMARY.md, quality.png.

CI — 2000 cluster-bootstrap повторов по original-family; paired tests только
на одинаковых вопросах. Сравнения exploratory, без multiple-testing correction.
Latency — локальный replay: embedding cache state указан в каждой строке и
отдельных summary группах. NER/query features вычисляются заранее, их inference
не входит в latency replay. Полный холодный online latency не измерен.
Peak RSS — sampled (10 ms) RSS процесса и его собственных дочерних процессов,
не точный аппаратный пик; запуск методов последовательный, общий cache и
allocator могут сохранять память. Для строгого cold/RSS исследования нужны
отдельные процессы/новые cache roots и отдельный protocol ID.
nodes/edges_read — логические возвращённые adjacency rows, не физические
чтения Neo4j. Index bytes — сериализованный baseline, graph bytes — payload,
не размер серверной Neo4j БД. graph_setup.json хранит время загрузки проекции.

## Лёгкая проверка инфраструктуры

```powershell
& $Py -X utf8 -m pytest tests/test_comparison_infra.py tests/test_graph_retrieval.py tests/test_retrieval_types.py tests/test_evidence_extraction.py tests/test_entity_linking_v2.py -q -rs
if ($LASTEXITCODE -ne 0) { throw 'Fixture verification failed' }
```

Тесты сравнения ожидают соседний MAIN worktree `Graph-RAG-MAIN-comparison`.
Они используют синтетические документы, fake linker и MockTransport,
но настоящий существующий BFS, evidence validator, BM25/RRF и limiter.
Модели, сеть, Neo4j и готовые корпуса в этих тестах не требуются.
