# CORPUS500-PAIRED-001

## SPEC

Вопрос: можно ли получить два корпуса одинаковых статей, сохранив исходные
аннотации и принимая только доступные открытые PDF? Проверяемая гипотеза:
из объединения готовых Corpus500-Random и Corpus500-Balanced удастся принять
500 валидных PDF; последовательность ID и аннотации будут строго совпадать
с первыми 500 успешными результатами фиксированной случайной перестановки.
Предыдущая оценка 647 PDF-кандидатов — ориентир, не зафиксированный результат
нового API-запроса и не гарантия 500 скачиваний.

Baseline — готовые экспорты CORPUS500-001, ноябрь 2026, run
`6c9c88c39fee9e81d86ec4200fc08b9e0e5e0c647aa58003b6b6b0c94bdbf27c`;
SHA документов и манифестов в `config/corpus500_graph_inputs.json`.
Новый протокол не использует балансировку. Альтернативные модели/методы
не сравниваются. Corpus200 исключён исходным контрактом; его файлы, Gold,
DEV/CAL/HOLDOUT и месячный API-курсор здесь не читаются. Проверяются размеры,
согласованность снимка и контрольные суммы обоих исходных экспортов.

OpenAlex обновляется только по этим 1000 ID, пакетами до 50 работ. Полные
ответы с датами и SHA сохраняются до отбора. Перестановка: сортировка ID,
`random.Random(5002026).shuffle`, Python 3.11; без возвращения и квот.
Пригодна локация `is_oa=true` с HTTP(S) `pdf_url`, из best/primary/locations.
Сохраняются лицензия (включая null, без выдуманного разрешения), версия,
landing URL и OA evidence. OpenAlex CC0 относится к метаданным; лицензии PDF
индивидуальны. Только открытые URL, без авторизации, обхода paywall/CAPTCHA
или коммерческого content API. 401/403/404 и HTML отклоняются. Отсутствие
лицензии явно отмечается; артефакты предназначены для локального исследования.

## DESIGN

Новый `cgraph.corpus500_paired` в RESEARCH и тонкий DAG
`research_corpus500_paired` в MAIN, без изменений старых DAG и Neo4j.
Выход только `<CORPUS500_ROOT>/paired/<run-key>/`. Seed, режим smoke (5)
или full (500), исходные SHA, версии кода/Python/зависимостей входят в run identity.
Атомарные SHA-защищённые checkpoint, FileLock на каталог, max_active_runs=1.
Обработка пакетами не больше оставшегося числа мест и workers (default 2,
максимум 4); принятие результатов строго по перестановке, а не времени ответа.
Без спекулятивного скачивания за пределами необходимого префикса.
Каждый завершённый результат сразу сохраняется; после прерывания успешные
PDF перепроверяются и переиспользуются, законченные отказы не пробуются снова.
Незавершённый запрос можно повторить. Отдельные checkpoint всех URL-попыток.
Повреждение опубликованного результата или checkpoint блокирует replay.

PDF: streaming, максимум 50 MiB, connect/read timeout 10/30 s, deadline 120 s
на HTTP-попытку, до 3 попыток для сети/429/5xx с ограниченным backoff;
максимум 5 OA-локаций на статью. Проверка сигнатуры, EOF, незашифрованного
PDF и дерева страниц pypdf; 1..2000 страниц с положительным размером.
SHA256 финального файла. Предел задач: refresh 1 h, downloads 6 h;
smoke имеет тот же протокол и отдельный ID, целевой размер 5.
LLM/API token budget=0, тяжёлых моделей=0; максимум 20 успешных пакетных
OpenAlex-запросов (+ bounded retries), PDF-запросы только до заполнения цели
или исчерпания кандидатов/таймаута. Платные API не используются.
При дефиците — FAIL с checkpoint и статистикой, без выдачи неполного корпуса
за Corpus500. Откат — остановить новый DAG, сохранить его каталог.

Выход: Corpus500-Abstract-Paired/documents.jsonl (исходный текст без изменений),
Corpus500-FullText-Paired/documents.jsonl (PDF refs), PDF-файлы, манифесты обоих
корпусов и общий manifest.json. Одинаковые ID/позиции; source provenance,
OpenAlex capture, DOI, выбранный/конечный URL, license, размер, страницы,
SHA текста/PDF/JSONL, code/data/config hashes. Публикация помечается завершённой
только корневым манифестом после проверки обеих сторон.

## TASKS / TESTS

1. Источники: неверные SHA/schema/count, пустые/невалидные строки, дубликаты,
   разные snapshots, несовпадение ID/DOI. Source hashes проверяются повторно.
2. Отбор: все доступные кандидаты участвуют; seed/order replay, без квот,
   медленный ранний успех не обгоняется быстрым поздним; fallback URL/статьи.
3. Сеть/PDF: timeout/429/5xx retries, 403/HTML/обрезанный/зашифрованный/пустой
   PDF, лимит размера, checkpoint после прерывания, повреждение SHA.
4. Парность: точные ID/order/text SHA, PDF SHA и манифесты; дефицит — ошибка.
5. Airflow 2.11 DagBag, последовательность стадий, bounded workers,
   tqdm через unbuffered subprocess stdout+stderr в сохранённых Task Logs.
6. Живой smoke на 5 документах из реальных экспортов и актуального OpenAlex;
   запись агрегатов в существующий MLflow data_expansion/outbox, read-back.
   Отдельный replay без новых загрузок. Полная выгрузка NOT RUN.

## VERIFY / REVIEW / PUBLISH

Метрики описательные: source_count, candidates, attempted/succeeded/failed,
HTTP attempts/retries/bytes, время стадий (wall seconds), download success rate
= accepted/attempted, число/доля каждого primary_topic.domain для candidates
и выбранного корпуса. Отказы/лицензии также в manifest; MLflow получает агрегаты
без URL/текстов. Не заявляются downstream-качество, доверительные интервалы
или репрезентативность исходной науки: OA и доступность PDF создают selection bias,
а исходное объединение Random+Balanced уже имеет собственное распределение.
Сетевые отказы зависят от времени; воспроизведение относится к сохранённым
capture/order/checkpoint, новый run может дать другой состав.

Точные команды, версии, PASS/FAIL/BLOCKED/NOT RUN, measured results, отдельное
личное ревью и публикация — `reports/corpus500_paired/VERIFICATION.md`.
Локальные task-коммиты после проверки; push запрещён запросом пользователя.

Документация API: [OpenAlex OA locations](https://help.openalex.org/data/works/open-access/),
[locations](https://help.openalex.org/data/locations/),
[pypdf PdfReader](https://pypdf.readthedocs.io/en/latest/modules/PdfReader.html).
