# COMP-RET-011 · Аппаратное ускорение

## SPEC

Гипотеза — хотя бы один профиль уменьшит warm p50 одиночного запроса относительно H0 при сохранении качества FROZEN retrieval. Основные показатели качества — Mean ARE по шести архитектурам, Hybrid Graph ARE и Evidence Recall на 91 HOLDOUT multi-hop вопросе. Проверка пригодности требует падения каждой основной метрики не более 1 п.п. по точечной оценке и нижней границы парного 95% CI не ниже −3 п.п. Это операционное правило выбора MVP. Статистическая незначимость сама по себе не устанавливает эквивалентность.

Наследуются Corpus200, условия использования исходных данных, 300 утверждённых вопросов, CALIBRATION 185 / HOLDOUT 115, полный multi-hop 240, Gold, точные offsets и шесть FROZEN-профилей. Исторический HOLDOUT ретроспективный. Используются [COMP-RET-010C](COMP_RET_010C.md), [реестр](../../config/retrieval_profiles_frozen.json) и опубликованный baseline `1f5e653ecfc6d81b7f3bb0310587abdccd13bd93`. Hy-MT3 1.8B Q4_K_M и E5-small-v2 имеют закреплённые веса и ревизии. Исходный протокол связывает каждую матрицу с исходным лицензированным снимком. Веса, Gold и индексы не публикуются заново. Gold передаётся только evaluator после построения контекста.

## DESIGN

- EXP-21A сравнивает A0/A1/A2. Выбор лучшего GPU по p50 и доле технического допуска на фиксированном пилоте, затем парный прогон CPU/GPU на 300. Используются неизменные prompt, sampling и C2 на первом ответе. Архив допускается только при точном поисковом входе и совместимых вычислениях.
- EXP-21B сравнивает B0 PyTorch CPU, B1 ORT CPU, B2 DirectML и B3 Vitis AI. Исходный индекс использует симметричный префикс `query: ` даже для чанков. Его preprocessing сохраняется. Пилот использует 30 вопросов и 30 детерминированных batch-16 из 271 сохранённого чанка. Каждый батч содержит 16 разных ID. При достижении конца фиксированной перестановки выборка переходит к её началу. Точные ID каждого батча сохраняются в отчёте. CPU parity проверяется до ускорителей. Измеряются синхронный model call и весь путь включая токенизацию, pooling, передачу и нормализацию.
- EXP-21C сравнивает C0 (существующий точный FP64 NumPy), C1 DirectML и C2 Vitis AI. Ускоренная FP32 MatMul сравнивается на тех же векторах. CPU применяет исходные пороги, стабильный порядок по ID и Top-K. Entity Linking использует тот же backend для двух замороженных матриц; нормализация, отсечение и ранжирование вне устройства. Отдельно записываются подготовка, вычисление и выбор Top-K. Если API не позволяет отделить копирование от синхронного вызова, обе стадии обозначаются явно.
- EXP-21D сравнивает H0–H3 и одну комбинацию из победителей компонентов, если она отличается. Латентность измеряется от исходного русского текста до полного пакета Hybrid Graph. После отбора на CALIBRATION выбранный претендент и H0 оцениваются по шести архитектурам на всех 300. HOLDOUT определяет подтверждение пригодности. При провале проверки итоговый профиль H0. Рабочий pipeline сохраняет прежний default.

Пилот фиксирован стратификацией по трём hop-категориям и пяти интервалам ранга длины. В каждом интервале два вопроса CALIBRATION определяются хешем ID и seed 20261217. Аппаратные настройки выбираются на CALIBRATION. Один последовательный запрос, ручной прогрев, холодный старт отдельно. Mean и перцентили NumPy с линейной интерполяцией. Speedup — p50 CPU / p50 варианта. ARE, Evidence Recall, Recall@K, MRR, nDCG поступают из FROZEN evaluator. Парные CI и sign-flip группируются по компонентам источников, 2000 повторов, seed 20261217, Holm для первичных сравнений. Отчёт показывает изменения в п.п., изменившиеся ячейки, состав сравнений и происхождение строк.

Ресурсный бюджет — один тяжёлый worker, 24 GiB дерева процессов, 4 GiB свободного диска и 1 GiB доступной RAM. Восемь потоков llama.cpp и Torch/BLAS/ORT по умолчанию. Внешние запросы и API/token cost равны нулю. Vitis проверяется с ограниченным временем первого вызова. Экспорт и компиляция учитываются отдельно. Измерение разделяемой памяти не складывается с RSS. Данные и конфигурация фиксируются в manifest, результаты измерений сохраняются атомарно по ячейкам. Resume привязан к этой подписи. Каталог нового прогона позволяет повторить исследование без изменения исходных снимков.

## TASKS / TESTS

| Контракт | Проверка |
|---|---|
| A0–A2, C2, устройство, GGUF, точный архив | Unit-тесты и dry-run на закреплённых входах, проверка логов при пользовательском запуске |
| B0–B3, tokenizer, mask, pooling, provider assignment | Синтетический ONNX и mock provider, parity на исследовательском наборе при пользовательском запуске |
| C0–C2, scores, пороги, tie-breaking, linking | Синтетические матрицы и тесты маршрутизации |
| H0–H3, latency, отсутствие кеша, paired quality | Mock pipeline и проверка отчёта, полный Corpus200 при пользовательском запуске |
| Сбой, Ctrl+C, resume, provenance | Тесты несовместимости, целостности и восстановления |

Переносимость между драйверами, FP32 rounding около порогов, shared memory contention, смешанное выполнение ONNX и ретроспективный split ограничивают интерпретацию. Доступность EP без доказательства исполнения не допускается в результаты.



## Устройство и ограничения

На машине разработчика обнаружены Ryzen 7 8845HS, 8 ядер / 16 потоков, 31.3 GiB видимой RAM, Windows 11 Pro build 26300, Radeon 780M с драйвером `31.0.22042.4001` и NPU `PCI VEN_1022 DEV_1502` с драйвером `32.0.20101.3760`. llama.cpp build 13171 (`88405c1af`) перечисляет Radeon как `Vulkan0`. Веса содержат 32 трансформерных блока. A0 запрашивает 0, A1 16, A2 33 с учётом выходного слоя. Принятые измерения GPU сопровождаются фактической выгрузкой и именем Vulkan-устройства из лога. [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

Python 3.11.9 и ORT 1.31.0 перечисляют CPU и Azure EP. Отдельные окружения DirectML и Vitis AI отсутствовали. DXGI перечисляет две записи Radeon 780M с индексами 0 и 1. Выбор индекса обязателен при неоднозначности. Для DirectML используются последовательная сессия и отключённые memory patterns. Первый вызов профилируется отдельно, подтверждённое смешанное выполнение включается через `-AllowMixed`. Полная подмена ускоренного EP на CPU отклоняется. [DirectML EP](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)

Для Hawk Point AMD использует Vitis AI X1 и `phoenix/4x4.xclbin` в INT8 flow. В таблице Ryzen AI 1.7 для PHX/HPT перечислен CNN INT8. NLP BF16 и OGA указаны для более новых платформ. Поддержка конкретной E5-модели, MatMul и форм вывода XDNA остаётся непроверенной. Установочный протокол 1.7 приводит драйвер `32.0.203.280`. Системные драйверы и настройки runner не изменяет. B3/C2 допускаются к измерению только при подтверждённом назначении NPU в отчёте Vitis и наличии выполненного ядра соответствующего EP в ORT profile. [Совместимость AMD Ryzen AI 1.7](https://ryzenai.docs.amd.com/en/1.7/relnotes.html) · [Установка и X1](https://ryzenai.docs.amd.com/en/1.7/inst.html) · [Назначение операторов Vitis](https://ryzenai.docs.amd.com/en/1.7/modelrun.html)

Эмбеддинги B0/B1 проверяются на cosine ≥ 0.99999 и L2 ≤ 0.002 для каждого элемента. FP32 DML/NPU MatMul использует постоянный initializer, одну сессию на матрицу и синхронный возврат CPU scores. Физическую резидентность ORT не подтверждает. Измеряется общий синхронный вызов и IPC round trip. Время DMA и чистого ускоренного ядра остаётся неизвестным. CPU формирует Top-K, применяя исходные параметры и сортировку. Windows счётчики памяти и busiest engine собираются выборочно по PID и DXGI LUID. Пользовательские запросы короче интервала счётчиков могут обходиться без образца. NPU memory/utilization — NOT AVAILABLE. Доли RAM, shared и dedicated GPU публикуются раздельно.

## Подготовка окружений

Работа из корня RESEARCH. Существующее исследовательское окружение остаётся источником Torch, tokenizer, evaluator и CPU ORT. Для экспорта установите только ONNX и его недостающую зависимость в отдельный каталог. DirectML устанавливается в отдельный Python с собственным ORT.

```powershell
$ResearchPy = (Resolve-Path artifacts/.venv-corpus200-ragas/Scripts/python.exe).Path
uv pip install --python $ResearchPy --target artifacts/.comp-ret-011-onnx --no-deps onnx==1.20.1 ml-dtypes==0.5.4
$env:PYTHONPATH = (Resolve-Path artifacts/.comp-ret-011-onnx).Path

uv venv --python 3.11 artifacts/.venv-comp-ret-011-dml
uv pip install --python artifacts/.venv-comp-ret-011-dml/Scripts/python.exe onnxruntime-directml==1.24.4 numpy==2.4.1
powershell -NoProfile -File scripts/calibration/run_comp_ret_011.ps1 -Probe -DmlDeviceId 0
```

[Wheel DirectML](https://pypi.org/project/onnxruntime-directml/1.24.4/)

Для опционального NPU установите Ryzen AI Software в отдельную conda-среду по инструкции AMD. Запустите PowerShell из активированной среды, чтобы Python унаследовал пути до DLL. Пример для среды `ryzen-ai-1.7.0` и стандартного каталога установки.

```powershell
conda activate ryzen-ai-1.7.0
$NpuPy = Join-Path $env:CONDA_PREFIX python.exe
$RyzenRoot = 'C:/Program Files/RyzenAI/1.7.0'
$NpuConfig = 'artifacts/comp-ret-011-npu.json'
@{ provider_options = @{ xclbin = "$RyzenRoot/voe-4.0-win_amd64/xclbins/phoenix/4x4.xclbin" } } |
    ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 $NpuConfig
powershell -NoProfile -File scripts/calibration/run_comp_ret_011.ps1 -Probe -DmlDeviceId 0 -NpuPython $NpuPy -NpuConfig $NpuConfig
```

XDNA пробует статические ONNX формы в отдельных сессиях с ограничением времени. Если EP не компилирует FP32, используйте только формат, поддерживаемый вашим SDK, с отдельным артефактом из исходного ONNX. Экспорт без benchmark сохраняет динамический E5, E5 batch 1/16 × 512 и три MatMul в `exports.json`.

```powershell
powershell -NoProfile -File scripts/calibration/run_comp_ret_011.ps1 -ExportOnnx -Output artifacts/comparison/COMP-RET-011-ONNX-SOURCE
```

AMD SDK выполняет преобразование вне runner. Калибровочные входы квантизации могут быть синтетическими или из CALIBRATION. HOLDOUT и Gold исключены. Файл `-NpuConfig` принимает секцию `artifacts.embedding` с ключами `e5-1` и `e5-16`, а также `artifacts.vector` с ключами `dense`, `entity-name` и `entity-context`. Для каждого файла укажите `path`, `precision` (`INT8`/ `BF16`), `sha256` и `source_sha256` из `exports.json`. Допускается единый ONNX файл с тем же внешним типом, формой и порядком тензоров. Runner сверяет контрольные суммы и измеряет его качество относительно CPU. На данном устройстве поддерживаемый конвертированный артефакт пока отсутствует. [AMD Quark для ONNX](https://quark.docs.amd.com/latest/onnx/)

## Пользовательский запуск

В примере выбрано DXGI-устройство 0 и явно разрешена подтверждённая смешанная обработка ONNX. Строгий режим включается при отсутствии `-AllowMixed`. Добавьте `-NpuPython $NpuPy -NpuConfig $NpuConfig` после подготовки Vitis. Для новой версии драйвера, runtime или набора входов используйте новый `-Output`.

```powershell
$Runner = 'scripts/calibration/run_comp_ret_011.ps1'
powershell -NoProfile -File $Runner -DryRun -DmlDeviceId 0 -AllowMixed
powershell -NoProfile -File $Runner -Stage A -DmlDeviceId 0 -AllowMixed
powershell -NoProfile -File $Runner -Stage B -DmlDeviceId 0 -AllowMixed
powershell -NoProfile -File $Runner -Stage C -DmlDeviceId 0 -AllowMixed
powershell -NoProfile -File $Runner -Stage D -DmlDeviceId 0 -AllowMixed
powershell -NoProfile -File $Runner -Stage All -DmlDeviceId 0 -AllowMixed
powershell -NoProfile -File $Runner -Stage All -DmlDeviceId 0 -AllowMixed -Resume
```

Запуск A/B/C/D по отдельности пополняет тот же каталог и переиспользует завершённые контрольные точки. При отдельном запуске D без A берётся конфигурация A2. Без B для аппаратного embedding выполняется CPU parity на batch-1 пилоте. H4 доступен после измерений компонентов, если получилась новая комбинация. `-Profile H0` запускает явный CPU профиль D. Для ограниченного D с другим профилем H0 измеряется в том же прогоне. Смена фильтра D требует нового выходного каталога.

Для прогона из коммита `d615c7b`, остановившегося на B16 после завершения A, повторите `-Stage All -Resume` с исходным каталогом и настройками. Runner сверит хеши кода, входы, окружение и каждую запись A0 с её контрольной точкой. Результаты продолжения сохраняются в `recovery-v2/` внутри исходного каталога. A0 переносится целиком, A1/A2 запускаются заново с `--log-verbosity 4`, затем выполняются B/C/D. Исходные манифест и результаты сохраняются. Следующий resume использует ту же команду с исходным каталогом.

Проверка исправления прошла в режиме чтения на исходном прогоне. Совпали 30 пилотных и 300 полных тёплых измерений A0, а также обе холодные контрольные точки. Все 30 батчей B16 содержат по 16 разных ID и вместе покрывают 271 чанк. Прошли 29 целевых тестов COMP-RET-011/009, Ruff, компиляция и dry-run. Измерения на Vulkan после исправления не выполнялись.

Точка измерения D — готовый контекст Hybrid Graph для принятого C2 запроса. Для отказов сохраняется время попытки и доля сформированных контекстов. Speedup считается по общим успешным запросам. Оценивание Gold выполняется после измерения. Завершившийся A может предоставить переводы для проверки качества D, когда сохраняются question ID, исходный текст, модель и backend. Точное совпадение C2 с архивом используется только в отдельном A-контроле с историческим CPU режимом одного потока. Synchronized model time ORT включает размещение выходов на CPU. Cold startup, экспорт, подтверждение назначения, steady state и выбор Top-K отражены отдельными полями.

Результаты записываются под `artifacts/comparison/COMP-RET-011-HARDWARE/`. Сводка — `README.md`, `results.json`, `timings.csv`, `measurements.csv`, `quality.csv`, `paired_quality.csv`. В `plots/` находятся PNG, SVG и PDF для измеренных показателей. Провайдер без наблюдений представлен статусом и технической причиной. `manifest.json`, `provenance.json`, `report_manifest.json`, `EXP-21[A-D].json`, `checkpoints/`, `logs/` и `onnx/` сохраняют версии, измерения, отчёты назначения и хеши. Данные и модели остаются локальными.



## VERIFY

| Проверка | Статус | Свидетельство |
|---|---|---|
| Контракты Corpus200, FROZEN snapshots, исходные переводы и GGUF | PASS | Dry-run проверил 300 вопросов, CALIBRATION 185, HOLDOUT 115, три группы по 10 на пилоте и 32 блока |
| Экспорт ONNX на синтетических токенах | PASS | Экспортированы E5 dynamic, 1×512, 16×512 и Dense/Entity Name/Entity Context MatMul. FROZEN runtime и неизменяемые матрицы открылись локально |
| CPU E5 PyTorch ↔ ORT на синтетических текстах | PASS | Четыре проверки форм и padding, максимальный L2 менее 0.0000007. Качество на Corpus200 этой проверкой не оценивалось |
| Mock EXP-21A/B/C/D и графики | PASS | Сквозной синтетический прогон проверил статусы, кеширование, выбор H2 и матрицу отчётов PNG/SVG/PDF |
| Целевые тесты COMP-RET-009/010/010B/010C/011, retrieval и Entity Linking | PASS | 143 теста |
| DirectML/Vitis и фактический Vulkan offload | NOT RUN | Проверена видимость Vulkan0/DXGI и NPU. В отдельные EP-среды runtime не устанавливался |
| Реальный EXP-21A/B/C/D и аппаратная производительность | NOT RUN | Генерации, полноразмерные сравнения и оценки retrieval по Corpus200 запускает пользователь |

```powershell
$env:PYTHONPATH = ((Resolve-Path artifacts/.comp-ret-011-dev-deps).Path +
    [IO.Path]::PathSeparator + (Resolve-Path artifacts/comp-ret-002-deps).Path)
& artifacts/.venv-corpus200-ragas/Scripts/python.exe -m pytest tests/test_comp_ret_009.py tests/test_comp_ret_010.py tests/test_comp_ret_010b.py tests/test_comp_ret_010c.py tests/test_comp_ret_011.py tests/test_comp_ret_004_retrieval.py tests/test_entity_linking_v2.py -q
ruff check scripts/calibration/comp_ret_011*.py scripts/calibration/hymt3_local.py tests/test_comp_ret_011.py
& artifacts/.venv-corpus200-ragas/Scripts/python.exe -m py_compile (Get-ChildItem scripts/calibration/comp_ret_011*.py | ForEach-Object FullName) scripts/calibration/hymt3_local.py tests/test_comp_ret_011.py
powershell -NoProfile -File scripts/calibration/run_comp_ret_011.ps1 -DryRun -DmlDeviceId 0
powershell -NoProfile -File scripts/calibration/run_comp_ret_011.ps1 -Probe -DmlDeviceId 0
powershell -NoProfile -File scripts/calibration/run_comp_ret_011.ps1 -ExportOnnx -Output artifacts/.comp-ret-011-dev-export
```
