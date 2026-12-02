# CORPUS500-PAIRED-KG-001 — протокол проверки

Контракт и критерии описаны в [CORPUS500_PAIRED_KG.md](../../docs/architecture/CORPUS500_PAIRED_KG.md).
Исходные версии — RESEARCH `93fb392` и MAIN `79dc1df`. Реализация ведётся в
изолированных рабочих деревьях, пока активны Balanced и Corpus200 RAGAS.
Модели, экспериментальные артефакты и данные сборщика читаются из
существующих mount. Полная сборка двух графов **NOT RUN** по запросу.
Push запрещён.

## Проверки до smoke графов

| Критерий | Результат |
| --- | --- |
| Общий проверенный вход | **PASS, smoke из 2 реальных пар.** Повтор подготовки в Docker вернул тот же манифест `9be15a0f8ccf852954a9fe663e510b52241f14015c79b2b78cda21e74ef3441a`. |
| Допуск 500 | **PASS, отрицательный Docker-тест.** Airflow вернул `Full graph build requires 500 verified pairs` для исходного smoke-экспорта с 5 парами. Каталог графов отсутствовал. MLflow доставил событие отказа. |
| Полный исходный экспорт | **BLOCKED.** `research_corpus500_paired / paired_full_001` в состоянии failed. В исходном checkpoint приняты 416 PDF из 647 испробованных кандидатов. У исходного run и recovery отсутствует итоговый manifest на 500. |
| Зависимости и Docker | **PASS.** Airflow 2.11.0, research Python 3.11.9, pypdf 7.2.0. Compose config проходит. DagBag ошибок импорта не показал. В обоих DAG `max_active_runs=1`, ручной запуск и один слот `research_corpus500_heavy`. Попытка взять тот же файловый lock из проверочного контейнера во время Balanced вернула Timeout. |
| Единый рецепт | **PASS, сверка конфигурации в Docker.** Scope seal одинаков для обеих проекций. E3 `fastino/gliner2.5-base-v1@54785d51df8d86a0d8f2eb212fec15871aad2c4d`, `knowledgator/gliner-relex-base-v1.0`, E5 `intfloat/e5-small-v2`; хеши моделей, онтология, пороги и настройки V2 в recipe. |
| Синтетическая изоляция и rollback | **PASS.** Отдельная проверка двумя поколениями в MemoryNeo4j для прежних и новых полных namespace. Сбой после commit до CURRENT, zero-write replay, запрет записи payload в чужой namespace. |
| Graphify | **PASS, рабочие деревья.** Оба исходных графа запрошены до анализа. RESEARCH обновлён AST-инкрементом. MAIN обновлён scoped AST-проходом без кластеризации после отказа стандартного обновления, защищавшего семантические узлы. Сверка Graphify подтвердила сохранение всех старых семантических узлов MAIN. |

Снимок входа `cee9926d2d677c168b100f17be57dcf0faa40a9e3d2e7a1b3e2740bbc9fd44f0`.
Обе статьи с лицензией CC BY. Извлечение использует все страницы с доступным
текстовым слоем. Offsets измерены в Unicode codepoints очищенного текста.
Счётчик токенов на этом этапе — разделённые пробелами последовательности;
он не суммирует перекрывающиеся модельные окна.

| Позиция и OpenAlex ID | Страниц | Токенов аннотации | Токенов полного текста |
| --- | ---: | ---: | ---: |
| 1 · W7225091892 | 29 | 301 | 11 215 |
| 2 · W7238394620 | 24 | 184 | 9 015 |

При первой попытке отрицательного Docker-теста чистый локальный image
`article-tracking-airflow-research-staged:2.11.0` оказался собран до добавления
pypdf. В изолированный контейнер перенесён установленный pypdf 7.2.0 из
рабочего scheduler, затем тест повторён. Текущий Dockerfile уже подключает
frozen extra `corpus500-paired`. Чистая пересборка image **NOT RUN**.

## Команды проверок

В изолированном RESEARCH с Python 3.11 и lock-зависимостями:

```powershell
$env:PYTHONPATH='src;scripts'
python -B -m pytest -p no:cacheprovider tests/test_corpus500_paired_graph.py tests/test_corpus500_recovery.py tests/test_corpus500_graph.py tests/test_corpus500_paired.py tests/test_build_relex_graphs.py tests/test_shared_concepts_v2.py tests/test_corpus_graph_v2.py tests/test_research_corpus_increment.py -q --tb=short
git diff --check
graphify update .
```

120 pytest PASS, включая smoke-gate, источник и checkpoint, совместимость
Random/Balanced и разрешённые переходы Neo4j. После добавления общей печати recipe и синтетического полного экспорта прошли 17 проверок парной подготовки и графов. Синтетический экспорт подтвердил весь порядок 500 ID и последнюю партию из 50 документов.

В изолированном Docker Airflow с DAG из MAIN и RESEARCH:

```powershell
docker exec corpus500-paired-dag-verify airflow dags list-import-errors -o json
docker exec corpus500-paired-dag-verify airflow pools get research_corpus500_heavy -o json
docker exec corpus500-paired-dag-verify python -m unittest discover -s /opt/paired-main-tests -p test_corpus500_graph_dags.py -q
docker exec corpus500-paired-dag-verify python -m unittest discover -s /opt/paired-main-tests -p test_corpus500_paired_graph_dags.py -q
docker exec -e PAIRED_DAG_FILE=/opt/airflow/dags/research_corpus500_paired.py corpus500-paired-dag-verify python -m unittest discover -s /opt/paired-main-tests -p test_research_corpus500_paired_dag.py -q
```

**PASS** — 6 + 4 + 4 unittest и 22 pytest проверки схемы и клиента tracking.
Команды последующего запуска и восстановления — в MAIN
`airflow/RESEARCH_CORPUS500_PAIRED_GRAPHS.md`.

## Live smoke и восстановление

Ожидание исходной задачи Balanced отслеживается по состоянию task_instance
в PostgreSQL Airflow. После освобождения общего lock изолированный Airflow
последовательно выполняет оба DAG в test mode. Запланированы намеренные
остановки после `1:publish` для abstract и `1:ner` для fulltext, затем повтор
с тем же входным SHA, smoke ID `verify_20261202a` и логической датой. Выполнение стадий и
read-back пока **NOT RUN**.
