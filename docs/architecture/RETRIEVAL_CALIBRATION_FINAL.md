# Итоги калибровки retrieval · COMP-RET-004–006

Калибровка закрыта. Пользователь утвердил все шесть конфигураций 13 декабря 2026 года. [Утверждённый реестр FROZEN](../../config/retrieval_profiles_frozen.json) задаёт параметры для последующих сравнительных экспериментов. Подбор этих параметров в рамках текущего исследования завершён. Исторический [снимок выбора](../../config/comp_ret_006_selected_profiles.json) сохраняет идентичность прогона COMP-RET-006.

## Цель и методология

Цель — повысить полноту обязательных доказательств на multi-hop и измерить сопутствующие затраты поиска и упаковки. В контрольных сравнениях каждая архитектура сопоставляется со своим профилем. Corpus200, KG, индекс, embeddings, модели, evaluator и Gold закреплены в манифестах и реестре. Gold используется для оценки после поиска.

COMP-RET-004 проверял по одному параметру за раз относительно фиксированного контроля (OFAT). Из 128 логических конфигураций получилось 94 уникальных профиля и 28 200 пар «профиль × вопрос». COMP-RET-005 проверил выбранные сочетания двух факторов. Из 57 логических конфигураций получилось 50 уникальных профилей и 15 000 пар, из которых 5 400 взяты из кеша OFAT. COMP-RET-006 применил совместно утверждаемые настройки и сравнил шесть выбранных профилей с шестью исходными контролями. [OFAT](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/summary/README.md) · [Взаимодействия](../../reports/retrieval/comp-ret-005-interactions-corpus200-hop-extension-v1/summary/README.md) · [Final Validation](../../reports/retrieval/comp-ret-006-final-validation-corpus200-hop-extension-v1/final_validation/README.md)

Основная метрика All Required Evidence (ARE) — доля вопросов, у которых все обязательные размеченные цитаты целиком покрыты упакованными окнами с совпадающими идентификатором документа, хешем текста и смещениями. Все **300 вопросов Corpus200 Hop Extension v1 использовались для калибровки**, включая 60 single-hop и 240 multi-hop, по 120 specific и abstract. Final Validation проводилась на этих же вопросах как совместная проверка на калибровочном наборе. Она не является независимым holdout. Парные 95% интервалы рассчитывались на 2 000 bootstrap-выборках компонент общих источников с seed 20261203. Для multi-hop использовалось 12 компонент.

## COMP-RET-004 · OFAT

В строках с последовательностями значения ARE на multi-hop приведены в порядке значений параметра. В каждой строке остальные параметры оставались на контрольных значениях соответствующей архитектуры.

| Эксперимент | Наблюдаемый результат ARE на multi-hop |
|---|---|
| [EXP-01 · Cosine](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_01_cosine/README.md) | При 0,75 / 0,80 / 0,85 показатели постоянны — Graph 37,92%, Hybrid Graph 75,00%, Full Hybrid Graph 72,50%. |
| [EXP-02 · Initial entities](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_02_initial_entities/README.md) | При 10 / 20 / 32 / 50 у Graph — 40,83 / 37,92 / 35,42 / 39,17%, у Hybrid Graph — 75,00 / 75,00 / 74,58 / 75,00%, у Full Hybrid Graph — 72,50 / 72,92 / 73,33 / 72,08%. |
| [EXP-03 · Глубина BFS](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_03_bfs_depth/README.md) | При 3 / 5 / 7 / 9 показатели постоянны — Graph 37,92%, Hybrid Graph 75,00%, Full Hybrid Graph 72,50%. |
| [EXP-04 · Соседи BFS](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_04_bfs_neighbors/README.md) | При 50 / 100 / 150 / 200 показатели постоянны — Graph 37,92%, Hybrid Graph 75,00%, Full Hybrid Graph 72,50%. |
| [EXP-05 · Рёбра BFS](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_05_bfs_edges/README.md) | При 1000 / 4000 / 8000 показатели постоянны — Graph 37,92%, Hybrid Graph 75,00%, Full Hybrid Graph 72,50%. |
| [EXP-06 · Кандидаты BFS](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_06_bfs_candidates/README.md) | При 200 / 800 / 1600 у Graph — 37,92% во всех точках, у Hybrid Graph — 75,00 / 75,42 / 75,42%, у Full Hybrid Graph — 72,50 / 72,92 / 72,92%. |
| [EXP-07 · Пути](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_07_paths/README.md) | При 5 / 50 / 75 / 100 у Graph — 37,92 / 47,08 / 48,33 / 48,33%, у Hybrid Graph — 75,00 / 68,33 / 67,08 / 66,25%, у Full Hybrid Graph — 72,50 / 72,92 / 72,92 / 72,92%. |
| [EXP-08 · Top-K](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_08_top_k/README.md) | ARE при 20 / 50 / 100 совпал внутри каждой архитектуры. BM25 — 70,42%, Dense — 70,83%, Hybrid — 72,92%, Graph — 37,92%, Hybrid Graph — 75,00%, Full Hybrid Graph — 72,50%. |
| [EXP-09 · Бюджет контекста](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_09_context_budget/README.md) | При 4096 → 8192 у BM25 ARE изменился с 70,42 до 75,42%, у Dense — с 70,83 до 74,17%, у Hybrid — с 72,92 до 77,08%, у Graph остался 37,92%, у Hybrid Graph вырос с 75,00 до 80,83%, у Full Hybrid Graph — с 72,50 до 77,08%. |
| [EXP-10 · RRF K](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_10_rrf_k/README.md) | При 30 / 60 / 100 у Hybrid — 73,33 / 72,92 / 72,50%, у Hybrid Graph — 75,00% во всех точках, у Full Hybrid Graph — 72,50 / 72,50 / 71,67%. |
| [EXP-11 · Вес графа](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_11_graph_weight/README.md) | При 0,25 / 0,50 / 1,00 / 2,00 у Hybrid Graph — 75,42 / 75,00 / 75,42 / 75,42%, у Full Hybrid Graph — 72,92 / 72,50 / 72,50 / 72,50%. |
| [EXP-12 · Вес BM25](../../reports/retrieval/comp-ret-004-ofat-corpus200-hop-extension-v1/exp_12_bm25_weight/README.md) | При 1,0 / 2,0 / 2,5 у Hybrid — 72,92 / 72,92 / 72,50%, у Full Hybrid Graph — 72,08 / 72,50 / 72,08%. |

## COMP-RET-005 · Взаимодействия

Эффект взаимодействия — парная разность разностей `Q(A,B) − Q(A,B₀) − Q(A₀,B) + Q(A₀,B₀)`. Интервалы exploratory, без поправки на множественные сравнения взаимодействий.

| Эксперимент | Максимумы ARE и парные контрасты |
|---|---|
| [EXP-13 · Пути × бюджет](../../reports/retrieval/comp-ret-005-interactions-corpus200-hop-extension-v1/exp_13_paths_budget/README.md) | Graph достиг 49,17% при 75 или 100 путях и 8192 или 16384 токенах. Hybrid Graph достиг 81,67% при 50 путях и обоих увеличенных бюджетах. Для 50 путей × 8192 у Hybrid Graph взаимодействие составило +7,50 п.п. с 95% ДИ [+3,59; +13,64]. Full Hybrid Graph достиг 77,50% при 50, 75 или 100 путях и обоих увеличенных бюджетах. |
| [EXP-14 · Initial entities × пути](../../reports/retrieval/comp-ret-005-interactions-corpus200-hop-extension-v1/exp_14_entities_paths/README.md) | Graph достиг 54,17% при 10 initial_entities и 75 или 100 путях. Для 10 × 75 взаимодействие составило +2,92 п.п. с 95% ДИ [−3,17; +4,43]. |
| [EXP-15 · Кандидаты BFS × пути](../../reports/retrieval/comp-ret-005-interactions-corpus200-hop-extension-v1/exp_15_candidates_paths/README.md) | Graph достиг 48,75% при 400 или 800 кандидатах и 75 путях. Для 400 × 75 взаимодействие составило +0,42 п.п. с 95% ДИ [−0,65; +2,96]. |

[Heatmap Hybrid Graph в EXP-13](../../reports/retrieval/comp-ret-005-interactions-corpus200-hop-extension-v1/exp_13_paths_budget/plots/heatmap_hybrid_graph_all_required_evidence_mean.png) · [Сводка и полные интервалы взаимодействий](../../reports/retrieval/comp-ret-005-interactions-corpus200-hop-extension-v1/summary/README.md)

## Утверждённые параметры и обоснование

Для всех профилей явно заданы Top-K **20** и бюджет контекста **8192** токена. Параметры, применимые только к графу или к объединению выдач, приведены отдельно.

| Архитектура | Cosine | Initial entities | Глубина BFS | Соседи | Рёбра | Кандидаты | Пути | RRF K | Вес BM25 | Вес Dense | Вес Graph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | — | — | — | — | — | — | — | — | — | — | — |
| Dense | — | — | — | — | — | — | — | — | — | — | — |
| Hybrid | — | — | — | — | — | — | — | 30 | 1,0 | 1,0 | — |
| Graph | 0,80 | 10 | 5 | 50 | 1000 | 200 | 75 | — | — | — | — |
| Hybrid Graph | 0,80 | 10 | 5 | 50 | 1000 | 200 | 50 | 30 | — | 1,0 | 0,25 |
| Full Hybrid Graph | 0,80 | 32 | 5 | 50 | 1000 | 200 | 50 | 30 | 2,0 | 1,0 | 0,25 |

BM25 и Dense сохраняют Top-20 после совпадения результата в EXP-08 и используют больший контекст по EXP-09. Для Hybrid EXP-09 поддержал бюджет 8192, EXP-10 — K=30, а вес BM25=1,0 совпал с 2,0 в EXP-12. Для Graph EXP-14 поддержал сочетание 10 кандидатов на упоминание с 75 путями. Бюджет 8192 выбран по EXP-13 и проверен совместно в COMP-RET-006. Для Hybrid Graph и Full Hybrid Graph сочетание 50 путей и 8192 токенов опирается на EXP-13, а веса и K — на EXP-10–12. Для Full Hybrid Graph решение о 32 initial_entities опирается на наблюдения EXP-02. Пользователь утвердил совместные конфигурации после COMP-RET-006.

Семантика `initial_entities` соответствует OFAT. Параметр задаёт Top-K на упоминание, глобальный предел равен `max(32, initial_entities)`. Порог GLiNER фиксирован на 0,15. Версии GLiNER, E5, retrieval и evaluator закреплены в реестре.

## COMP-RET-006 · Final Validation

Сверены 3 600 наблюдений на шести выбранных профилях и шести контролях. Из 1 800 выбранных пар 600 получены из кеша и 1 200 вычислены в этом прогоне. Для каждой архитектуры наблюдаемый ARE вырос относительно её исходного контроля.

| Архитектура | Контроль ARE | Выбранный ARE | 95% ДИ выбранного ARE | Δ, п.п. | Парный 95% ДИ Δ, п.п. |
|---|---:|---:|---:|---:|---:|
| BM25 | 70,42% | 75,42% | [69,74; 90,91]% | +5,00 | [+2,70; +9,46] |
| Dense | 70,83% | 74,17% | [68,67; 88,46]% | +3,33 | [0,00; +8,25] |
| Hybrid | 72,92% | 77,50% | [71,61; 95,56]% | +4,58 | [+3,16; +10,87] |
| Graph | 37,92% | 54,58% | [45,76; 62,59]% | +16,67 | [+14,06; +24,00] |
| Hybrid Graph | 75,00% | **80,00%** | [75,80; 90,59]% | +5,00 | [+2,22; +8,70] |
| Full Hybrid Graph | 72,50% | 76,67% | [70,69; 93,75]% | +4,17 | [+2,27; +8,86] |

Hybrid Graph показал максимальный наблюдаемый ARE. Парная разность Hybrid Graph − Hybrid составила **+2,50 п.п.** с 95% ДИ **[−13,09; +5,43] п.п.** Интервал включает ноль, поэтому статистически значимое превосходство Hybrid Graph над Hybrid пока не установлено. Для Dense парный bootstrap Δ к контролю также включает ноль. Отдельная таблица Мак-Немара с поправкой Холма сравнивает каждый профиль с его контролем. Эти результаты следует читать вместе с интервалами по общим источникам. [График ARE](../../reports/retrieval/comp-ret-006-final-validation-corpus200-hop-extension-v1/final_validation/plots/all_required_evidence.png) · [Парные сравнения архитектур](../../reports/retrieval/comp-ret-006-final-validation-corpus200-hop-extension-v1/final_validation/pairwise_architectures.csv) · [Тесты с поправкой Холма](../../reports/retrieval/comp-ret-006-final-validation-corpus200-hop-extension-v1/final_validation/paired_statistics.csv)

### Качество, задержка и контекст

Все значения ниже рассчитаны на multi-hop. Задержка поиска — сумма отнесённых фаз и включает сохранённые значения вычислительных этапов. Время чтения кеша и упаковки учитывается отдельно.

| Архитектура | Средняя задержка, контроль → выбранная, с | Выбранная p50 / p95, с | Средние токены, контроль → выбранная |
|---|---:|---:|---:|
| BM25 | 1,492 → 1,492 | 1,234 / 2,996 | 4057 → 6624 |
| Dense | 1,275 → 1,275 | 0,745 / 1,954 | 4059 → 6640 |
| Hybrid | 1,320 → 1,318 | 0,776 / 1,997 | 4096 → 6741 |
| Graph | 3,273 → 3,304 | 3,074 / 5,010 | 1504 → 4294 |
| Hybrid Graph | 4,522 → 4,531 | 3,900 / 6,127 | 4074 → 7115 |
| Full Hybrid Graph | 4,585 → 5,316 | 4,373 / 9,534 | 4096 → 6678 |

По ARE и средней задержке Pareto-фронт выбранных профилей образуют **Dense, Hybrid и Hybrid Graph**. Hybrid Graph дал дополнительные 2,50 п.п. наблюдаемого ARE относительно Hybrid при средней задержке 4,531 с против 1,318 с. По ARE и среднему числу токенов на фронте находятся **Graph, BM25, Full Hybrid Graph, Hybrid и Hybrid Graph**. Graph расходует меньше всего токенов, а Hybrid Graph даёт максимальный ARE при наибольшем контексте. [Pareto по задержке](../../reports/retrieval/comp-ret-006-final-validation-corpus200-hop-extension-v1/final_validation/plots/pareto_latency_seconds.png) · [Pareto по токенам](../../reports/retrieval/comp-ret-006-final-validation-corpus200-hop-extension-v1/final_validation/plots/pareto_tokens.png) · [График задержки](../../reports/retrieval/comp-ret-006-final-validation-corpus200-hop-extension-v1/final_validation/plots/latency_seconds.png)

## Ограничения и загрузка для последующих экспериментов

Результаты зависят от одного закреплённого набора Corpus200, отмеченных источников и среды измерения. Пересечение источников между вопросами сокращает число независимо ресэмплируемых компонент. Интервалы относятся к повторной оценке на калибровочных вопросах. Задержка с переиспользованными замерами описывает атрибуцию фаз текущего retrieval, а не свежий замер end-to-end. Перенос в production и отдельный итоговый бенчмарк находятся за пределами этого утверждения.

Последующие сравнительные скрипты используют `calibration.retrieval_profiles.load_frozen_profiles()`. Загрузчик возвращает существующие объекты `Trial`, проверяет хеш профилей и требует явного задания каждого применимого параметра. Исходные контроли остаются доступными для сравнения. Хеши публикаций и снимка выбора сохраняются в реестре.

## Проверки при закрытии

- **PASS** — все шесть профилей загрузились через исходный валидатор OFAT и полностью совпали с COMP-RET-006, включая типы значений и ключи профилей. Тест отрицательного случая подтвердил, что пропущенный параметр отклоняется даже при совпадении с прежним значением по умолчанию.
- **PASS** — сверены 2 118 SHA-256 из публикаций COMP-RET-004/005/006 и исходный снимок выбора. Различий между историческими файлами и соответствующими опубликованными коммитами нет.
- **PASS** — 12 изолированных тестов, Ruff F821/F823, статическая компиляция и 28 ссылок в итоговом документе.
- **NOT RUN** — новые измерения, повторная калибровка и итоговый бенчмарк. Закрытие основано на опубликованных наблюдениях.
