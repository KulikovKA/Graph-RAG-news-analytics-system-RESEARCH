# Architecture C — Small Classifier Pipeline (C-001)

Работающий исследовательский CPU pipeline: GLiNER-small → contextual kinds → bounded directed pairs → обученный marked-pair classifier → правила scope/qualifiers → консервативные concepts → проверка exact evidence → JSON. Генеративные модели не используются.

На независимых от обучения **четырёх DEV validation-документах** exact typed entity F1 = **0,4154**, raw relation F1 = **0,0448**, relation F1 после gates = **0**. При Gold entities в отдельной RE-диагностике F1 после gates = **0,1127**. Это исполняемый начальный baseline с низким качеством отношений. Полные результаты и ограничения: [C001_REPORT.md](reports/C001_REPORT.md).

Подключение к общему MLflow, импорт исторических агрегатов и схема будущего Judge описаны в [руководстве tracking](tracking/README.md).

## Структура

```text
config/c001.json              единый конфиг, seed, модели, thresholds, budgets
contracts/                    неизменная ontology v1.0, проекция без Gold-примеров,
                              DEV allowlist/hashes, split, model hashes, JSON Schema
src/cgraph/
  inputs.py, prepare.py        проверка и получение только DEV inputs
  labels.py                   отдельный доступ к train/evaluation labels
  ner.py, candidates.py       GLiNER spans, направленные ограниченные пары
  relations.py                обучаемые sigmoid linear heads, NO_RELATION/ABSTAIN
  rules.py, validation.py      scope, числа, linking, exact evidence, schema
  pipeline.py, cli.py          extraction и отдельные train/evaluation команды
scripts/                      audit inference, формирование отчёта
tests/                        контрактные и обучающие тесты
reports/                      реальные метрики, execution manifests, примеры
data/inputs/, data/labels/     создаются отдельно; исключены из Git
artifacts/                    локальные weights и predictions; исключены из Git
uv.lock                       полные закреплённые зависимости с хешами
```

## Финальное сравнение retrieval

- [COMP-RET-012 / EXP-22](docs/architecture/COMP_RET_012.md) — спецификация, runner, проверки и пользовательский запуск с resume.
- [Запись эксперимента EXP-22](config/comp_ret_012.json) — источник H4, статус и закреплённый бюджет измерений.
- [Завершённый COMP-RET-012](reports/retrieval/comp-ret-012-final/completed-v1/README.md) — проверенные измерения, статистика, графики и рекомендация MAIN.

## Запуск

Нужны Python **3.11**, [uv](https://docs.astral.sh/uv/), CPU и интернет для первоначального получения разрешённых данных и моделей. Команды одинаковы для PowerShell и WSL2 Ubuntu; выполнять из корня нового репозитория. Нативная Windows проверена реальным запуском. WSL2 не запускалась; для Linux в lock выбран CPU-only PyTorch без CUDA-зависимостей.

```console
uv sync --frozen --extra test
uv run --no-sync cgraph fetch-dev
uv run --no-sync cgraph download-models
uv run --no-sync cgraph train
uv run --no-sync python scripts/assert_label_free_inference.py --subset all --output artifacts/dev_e2e
uv run --no-sync cgraph evaluate --subset validation --predictions artifacts/dev_e2e --output reports/validation_e2e.json
uv run --no-sync cgraph evaluate --subset train --predictions artifacts/dev_e2e --output reports/train_descriptive_e2e.json
uv run --no-sync cgraph diagnose-re --subset validation --output artifacts/dev_gold_re
uv run --no-sync cgraph evaluate --subset validation --predictions artifacts/dev_gold_re --output reports/validation_gold_entities_re.json
uv run --no-sync python -m pytest -q
uv run --no-sync python scripts/build_c001_report.py --e2e artifacts/dev_e2e --diagnostic artifacts/dev_gold_re
```

Для обычного extraction без audit wrapper:

```console
uv run --no-sync cgraph extract --subset validation --output artifacts/another_run
```

Каталог output должен быть новым/пустым: существующие runs не перезаписываются. `evaluate` читает только перечисленные документы выбранного subset и отдельно проверяет их IDs, chunk hashes, JSON Schema, exact spans и отсутствие пересечения validation с train модели.

Вместо `fetch-dev` можно импортировать DEV из уже имеющегося исходного проекта:

```console
uv run --no-sync cgraph import-dev --source-root "C:/Users/Kirill/Desktop/Graph-based RAG for article analysis"
```

`fetch-dev` получает только DEV source snapshot, release manifest и 12 явно перечисленных DEV Gold-файлов с pinned upstream commit. CALIBRATION/HOLDOUT texts, annotations и review packets не загружаются. Ни source clone, ни старая инфраструктура для исполнения не нужны.

## Entity Typing V2

Локальный эксперимент T1 / Qwen thinking OFF / ON / offline hybrid: [инструкция для Windows](docs/ENTITY_TYPING_V2_README.md). Ночной launcher — `.\run_all_night.ps1`, основной набор full (1211), автоматический resume, проверка полноты и ZIP. `.\run_all_night.ps1 -DryRun` проверяет полный набор без inference. Python CLI — `python scripts/run_entity_typing_v2.py`.

## Модели и контракт

- NER: [urchade/gliner_small-v2.1](https://huggingface.co/urchade/gliner_small-v2.1), revision `4e091416cf7c3481db542c2a3d26156916f3a47f`, Apache-2.0. CPU float32, strict загрузка весов, nested mentions сохраняются. Измерено 152 648 704 параметра; это отличается от округлённой таблицы model card.
- Tokenizer/backbone config: [microsoft/deberta-v3-small](https://huggingface.co/microsoft/deberta-v3-small), revision `a36c739020e01763fe789b4b85e2df55d6180012`, MIT по model card. Backbone config встраивается локально, обращения к mutable main отсутствуют. Все downloaded file SHA-256 в `contracts/model_files.json`.
- RE: **обучаемые case-sensitive TF-IDF marked-pair linear sigmoid heads**, one-vs-rest logistic regression. Это компактный лексический classifier, без pretrained RE encoder. 23 relation outputs + NO_RELATION; несколько labels на паре допустимы. ABSTAIN — отдельное решение по confidence/conflict/capabilities. Параметры сериализуются в NPZ, features — JSON; pickle не используется. Точная identity обученной модели в `reports/training_metadata.json`. Fine-tuning SciBERT и encoder RE в C-001 не выполнялись.
- `INTEGRATED_IN` и `OPTIMIZES` присутствуют в интерфейсе, но не обучены из-за нулевого support в train; `unsupported_labels` сохраняются на парах. На неопределённых таких парах не выдаётся полный NO_RELATION.

Ontology original сохранена без изменения байтов. Inference читает только отдельную проекцию нормативных definitions/domain/range/qualifier rules без source examples и document-specific boundaries. Gold читает только обучение, диагностика и evaluator; audit wrapper запрещает открывать labels и оригинальную ontology, импорт annotation-модуля и все сетевые соединения во время extraction.

Seed 42; cluster-disjoint train: D004, D010, D017, D024, D026, D038, D060, D078. Validation: D001, D003, D035, D092. Кластеры — доступный консервативный proxy, не независимо подтверждённые семейства публикаций. D024 имеет `exhaustive_relations=false`, поэтому даёт только positive training examples, без assumed negatives.

## Ограничения

Scope и qualifiers поддержаны частично. Числа/единицы извлекаются, но не назначаются соседним отношениям автоматически. Unresolved conditions, сложное отрицание, comparison/distribution, overlapping relation endpoints и required qualifiers дают ABSTAIN. Accepted assertions имеют **ACCEPTED_PROVISIONAL**, `qualifier_status=UNKNOWN` и не получают credit в строгой qualified relation метрике. Lexical predicate screen уменьшает co-occurrence false positives, но не является независимым semantic verifier.

Полноценные contextual roles, coreference, cross-sentence RE, n-ary condition attachment, calibrated NLI, расширенный scientific NER fine-tuning и междокументное identity resolution оставлены для C-002. Пороги не настраивались по validation. Тесты на искусственных минимальных примерах не смешиваются с метриками реального DEV.

При первом скачивании Xet завис в этом окружении; `download-models` использует HTTPS с timeout и проверяет закреплённые хеши. Transformers 5.1.0 выводит generic Mistral-regex warning при загрузке этого локального DeBERTa tokenizer; он зафиксирован в отчёте, tokenizer fix для другой архитектуры не применён.

Weights, cache, labels и полные локальные predictions в Git не добавляются. В отчёт включены только разрешённые DEV-примеры, метрики и provenance. Лицензии внешних моделей не распространяются автоматически на исходный dataset и ontology; их provenance сохранён отдельно.
