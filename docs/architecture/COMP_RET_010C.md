# COMP-RET-010C · Validator Ablation

## SPEC

Гипотеза — изменение допуска сохранённого первого перевода влияет на покрытие обязательных evidence spans. Сравниваются C0 (V1), C1 (непустая строка) и C2 (техническая проверка). Hy-MT3 1.8B Q4, Corpus200, 300 вопросов, FROZEN-профили и разбиение 185/115 наследуются от COMP-RET-010B. Основной endpoint — 91 ретроспективный HOLDOUT multi-hop. Все вопросы уже участвовали в предыдущем исследовании.

Corpus200 содержит 240 multi-hop вопросов. Лицензия модели Apache-2.0, условия использования данных, evaluator, evidence offsets и retrieval budget наследуются от исходного протокола. Разбиение, конфигурации и provenance проверяются по закреплённым входам. [COMP-RET-010](COMP_RET_010.md) · [COMP-RET-010B](COMP_RET_010B.md) · [FROZEN profiles](../../config/retrieval_profiles_frozen.json)

## DESIGN

Используются только первые сохранённые ответы и совместимые checkpoints COMP-RET-009/010/010B. Поиск вычисляется один раз на question ID, точный текст и профиль. Блокировки дают нулевой ARE. Пары сравниваются percentile bootstrap и sign-flip по компонентам источников, 2000 повторов, seed 20261217, Holm для шести основных сравнений. Gold доступен только evaluator. Увеличение допуска не может уменьшить безусловный ARE при одинаковом тексте и независимом поиске. Retrieval success не является оценкой точности перевода.

Бюджет — ноль генераций и внешних запросов, до 24 GiB RAM, 4 GiB диска, один поток Torch/BLAS и до восьми retrieval workers. При сбое используется resume в отдельном каталоге. Снимки, fingerprints, evaluator и профили проверяются перед запуском. Манифест и checkpoints привязаны к версии кода и исходному архиву.

Контроль C0 воспроизводит архивное решение и точный поисковый вход A0/P0. C1 передаёт полный `raw_translation`. C2 отклоняет непригодную строку, известную причину незавершения, служебные токены, явную обёртку или управляющие символы, а также явно русскоязычный ответ. Отсутствие метаданных генерации допускается. Языковая эвристика проверяет преобладание кириллицы среди слов. Кандидаты, которые проходят C1 и C2, разделяют одну оценку при совпадении question ID, полного текста и ключа профиля.

Mean ARE усредняет бинарное полное покрытие обязательных evidence spans по шести архитектурам и вопросам. Hybrid Graph ARE использует одну архитектуру. Recall@K, Evidence Recall, MRR и nDCG поступают из FROZEN evaluator. В Conditional ARE знаменатель включает допущенные наблюдения. Вклад снятия блокировки в ARE равен сумме успехов вновь допущенных ячеек, делённой на число всех ячеек соответствующего разреза. Вклад новых блокировок учитывается отдельно. Восстановленный вопрос имеет хотя бы одну вновь допущенную успешную ячейку в заданном наборе архитектур. Парный эффект измеряется в процентных пунктах. Успех по ARE и отсутствие значимости не устанавливают научную эквивалентность перевода.

Для C0 время самой проверки V1 недоступно. Его stage-sum использует доступные архивные стадии генерации и retrieval с упаковкой. Для C1/C2 в stage-sum добавляется текущее время проверки. Покрытие стадий и источник каждого наблюдения сохраняются. Суммарное время вызовов evaluator по worker и peak RSS retrieval-сессий показываются отдельно.

## TASKS / TESTS

| Проверка | Статус | Свидетельство |
|---|---|---|
| Допуск, C0, exact-text reuse, совместимость и frozen provenance | PASS | Целевые тесты и dry-run сверили P0 с A0 на всех шести профилях. Заблокированные ячейки исключены из индекса |
| Checkpoints, Ctrl+C, resume, дедупликация | PASS | Mock integration прервала запуск после записи уникального поиска. Resume восстановил логические строки без повторных вызовов и без открытия runtime |
| Знаменатели, вклад допуска, парная статистика и отчёт | PASS | Синтетическая матрица проверила метрики, компоненты источников, Holm, CSV, JSON, Markdown, контрольные суммы и 36 файлов графиков |
| Тесты, Ruff и компиляция | PASS | 100 тестов COMP-RET-010/010B/010C |
| Новый benchmark, реальный инференс и новые оценки retrieval | NOT RUN | Проверки разработки и сухой запуск |

```powershell
& artifacts/.venv-corpus200-ragas/Scripts/python.exe -m pytest tests/test_comp_ret_010.py tests/test_comp_ret_010b.py tests/test_comp_ret_010c.py -q
ruff check scripts/calibration/comp_ret_010c.py scripts/calibration/comp_ret_010c_report.py tests/test_comp_ret_010c.py
& artifacts/.venv-corpus200-ragas/Scripts/python.exe -m py_compile scripts/calibration/comp_ret_010c.py scripts/calibration/comp_ret_010c_report.py tests/test_comp_ret_010c.py
powershell -NoProfile -File scripts/calibration/run_comp_ret_010c.ps1 -DryRun
```

Dry-run подтвердил 300 вопросов и первых переводов, 33 отказа V1, 5400 логических наблюдений, 4938 архивных наблюдений, 198 блокировок и 132 уникальных ключа без архивной оценки. Одна новая оценка может заполнить обе ячейки C1/C2. 132 — верхняя граница вычислений при пустых checkpoints и без дополнительных попаданий в совместимый runtime-кеш. Новых генераций 0. Закреплённая подпись 010B — `dec37a1bfc5edcd0887c1ea3f604081f36c77cdcbdf93ceb51947b0251be3d09`.

## Запуск и артефакты

```powershell
powershell -NoProfile -File scripts/calibration/run_comp_ret_010c.ps1 -Workers 4
```

Чтобы продолжить после прерывания, повторите команду с тем же каталогом и параметрами. Прогон использует локальные входы COMP-RET-009/010/010B и FROZEN snapshots. После завершения каталог `artifacts/comparison/COMP-RET-010C-VALIDATOR-ABLATION/` содержит `README.md`, `summary.json`, `results.json`, `manifest.json`, `report_manifest.json`, `complete.json`, `retrieval_metrics.csv`, `per_question_metrics.csv`, `admission_metrics.csv`, `paired_statistics.csv`, `rejected_candidates.csv`, `plots/` и `checkpoints/`. Синтетические отчёты создаются в каталоге pytest.
