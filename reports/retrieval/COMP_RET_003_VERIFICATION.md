# COMP-RET-003 · запуск и проверка

[Спецификация и ограничения](../../docs/architecture/COMP_RET_003.md)

## Условия запуска

Команды выполняются из корня RESEARCH в локальном окружении
COMP-RET-002. Нужны три соседних checkout COMP-RET-001, MAIN primitives
и Corpus200 Hop Extension v1. Preflight проверяет зафиксированные
версии кода, моделей, графа и индекса. Нужны 1500 checkpoint
завершённого COMP-RET-002 в `artifacts/comparison/COMP-RET-002` или
явно заданный `--source-run`. Раннер сверяет опубликованные метрики
и читает кэш эмбеддингов предыдущего прогона. Новые записи и MLflow
пишутся в каталог `--output`.

```powershell
$python = '.\artifacts\.venv-corpus200-ragas\Scripts\python.exe'
$runner = '.\scripts\run_comp_ret_003.py'
$dest = '.\artifacts\comparison\COMP-RET-003'

& $python -X utf8 $runner --experiment EXP-01 --workers 4 --output "${dest}-exp01"
& $python -X utf8 $runner --experiment EXP-02 --workers 4 --output "${dest}-exp02"
& $python -X utf8 $runner --experiment EXP-03 --workers 4 --output "${dest}-exp03"
& $python -X utf8 $runner --experiment EXP-04 --workers 4 --output "${dest}-exp04"
& $python -X utf8 $runner --experiment EXP-05 --workers 4 --output "${dest}-exp05"
& $python -X utf8 $runner --experiment EXP-06 --workers 4 --output "${dest}-exp06"

& $python -X utf8 $runner --experiment all --workers 4 --output $dest
& $python -X utf8 $runner --experiment all --workers 4 --output $dest --resume
```

Для отдельного живого Top-K сравнения используйте новый каталог.
Ранжирование для Top-30 и Top-50 строится заново на тех же профилях
и с тем же лимитом путей 5.

```powershell
& $python -X utf8 $runner --experiment EXP-01 --top-k-sweep --workers 4 --output "${dest}-top"
```

При возобновлении сохраняйте выбор экспериментов, `--smoke` и
`--top-k-sweep`, если они применялись. `--stop-after N` завершает
процесс с кодом 75 после N новых вопросов. Возобновление завершённого
запуска проверяет маркер и checkpoint и сохраняет существующие отчёты.
`--max-rss-gib` задаёт лимит процесса, по умолчанию 12 ГиБ.
Число воркеров выбирается из 1, 2, 4 и 8.

## Проверка

```powershell
& $python -X utf8 -m pytest tests/test_comp_ret_002.py tests/test_comp_ret_003_trials.py tests/test_comp_ret_003_graph.py tests/test_comp_ret_003_stats.py -q

$w4 = "${dest}-accepted-w4"
& $python -X utf8 $runner --smoke --workers 4 --experiment all --top-k-sweep --output $w4 --stop-after 4
& $python -X utf8 $runner --smoke --workers 4 --experiment all --top-k-sweep --output $w4 --resume
$w1 = "${dest}-accepted-w1"
& $python -X utf8 $runner --smoke --workers 1 --experiment all --top-k-sweep --output $w1 --stop-after 9
& $python -X utf8 $runner --smoke --workers 1 --experiment all --top-k-sweep --output $w1 --resume
```

| Проверка | Статус | Наблюдение |
| --- | --- | --- |
| Сфокусированные тесты | PASS | 20, включая изоляцию текста запроса, один BFS на профиль, строгую фильтрацию доказательств, replay и статистику |
| Реальный smoke | PASS | 9 вопросов, 3 каждого типа, включая 1 трёхшаговый. На обоих прогонах 414 конфигураций метод–вопрос, 4743 представления и 2040 статистических строк |
| Паритет с COMP-RET-002 | PASS | 189 конфигураций и 1575 исходных представлений вручную сверены с неизменными checkpoint, включая лимит путей 5 и бюджеты 512–4096 |
| Расширенные пределы | PASS | Проверены 8 лимитов путей, реально получено до 146 валидных путей. Живая выдача дошла до Top-30 и Top-50 |
| 1 и 4 воркера | PASS | Равны SHA ранжирований, все метрики качества, диагностические поля, графовые счётчики и статистические результаты. Измеренное время исключено из проверки детерминизма |
| Возобновление | PASS | Возобновление с 4 из 9 вопросов сохранило SHA-256 исходных записей. Одноворкерный прогон остановлен после 9 checkpoint до отчёта, отчёт сформирован через `--resume`. Повторный `--resume` проверил завершённый прогон с прежними SHA-256 отчётов |
| Внешняя сеть и ресурсы | PASS | 0 сетевых попыток в обоих маркерах. Peak RSS 3,498 и 3,499 ГиБ |
| Полное исследование | NOT RUN | Команды для 300 вопросов предназначены для ручного запуска |

Артефакты smoke хранятся в `artifacts/comparison/COMP-RET-003-accepted-w1`
и `artifacts/comparison/COMP-RET-003-accepted-w4`. Идентификаторы
локальных MLflow run — `dbef6b2ec0464d668d89c399daf66e81` и
`3f9269ec5c8e466cb9659f878c89dfec`. Хеши реализации поиска, оценки и
статистики совпадают между прогонами. Финальная обработка отчёта и
завершённого resume проверена в одноворкерном прогоне. В smoke выбран
один вопрос из когорты выигрышей. Разбор всех 27 проигрышей и 32
выигрышей входит в ручной EXP-02.
