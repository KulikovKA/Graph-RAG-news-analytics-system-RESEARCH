param(
    [string]$SourceRoot = (Join-Path $PSScriptRoot '../../Graph-RAG-news-analytics-system-RESEARCH'),
    [string]$MainRoot = (Join-Path $PSScriptRoot '../../Graph-RAG-MAIN-comparison'),
    [string]$RunRoot = (Join-Path $PSScriptRoot '../artifacts/comparison/COMP-RET-001-Corpus200-live-audit'),
    [string]$Python,
    [switch]$PrepareOnly,
    [switch]$Smoke,
    [ValidateSet(1, 4)][int]$Workers = 1,
    [switch]$ReuseSequential,
    [ValidateRange(1, 100000)][int]$StopAfter
)

$ErrorActionPreference = 'Stop'
if (Get-Variable PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$SourceRoot = (Resolve-Path -LiteralPath $SourceRoot).Path
$MainRoot = (Resolve-Path -LiteralPath $MainRoot).Path
$RunRoot = [IO.Path]::GetFullPath($RunRoot)
$Config = Join-Path $PSScriptRoot '../config/comparison/experiment.json'
$Cli = Join-Path $PSScriptRoot 'comparative_retrieval.py'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:TOKENIZERS_PARALLELISM = 'false'
if (!$Python) {
    $Python = Join-Path $SourceRoot '.venv/Scripts/python.exe'
    # Дополнительные закреплённые зависимости готового Codex RAGAS окружения.
    $RagasDependencies = Join-Path $SourceRoot 'artifacts/.venv-corpus200-ragas/Lib/site-packages'
    if (Test-Path -LiteralPath $RagasDependencies) {
        $env:PYTHONPATH = $RagasDependencies
    }
}

function Invoke-Comparison {
    & $Python -X utf8 $Cli @args
    if ($LASTEXITCODE -eq 75) { exit 75 }
    if ($LASTEXITCODE -ne 0) { throw "COMP-RET-001 $($args[0]): exit $LASTEXITCODE" }
}

$Corpus = Join-Path $RunRoot 'corpus.json'
$Graph = Join-Path $RunRoot 'graph.json'
$Recipe = Join-Path $RunRoot 'embedding.json'
$Plan = Join-Path $RunRoot 'plan.json'
$Features = Join-Path $RunRoot 'features-calibration.json'
$Index = Join-Path $RunRoot 'baseline-index.json'
$Cache = Join-Path $RunRoot 'cache'
$Questions = Join-Path $SourceRoot 'artifacts/corpus200_ragas_codex_v2_300/questions.jsonl'
$GraphRoot = Join-Path $SourceRoot 'artifacts/corpus200_production_shared_concepts_v2'
$E5Root = Join-Path $SourceRoot '../embedding-models/intfloat__e5-small-v2'
$NerRoot = Join-Path $SourceRoot 'artifacts/ner_v2/models/gliner25'

if (!(Test-Path -LiteralPath $Corpus)) {
    Invoke-Comparison seal-corpus --corpus Corpus200 --input-root (Join-Path $SourceRoot 'data/corpus200') --output $Corpus
}
if (!(Test-Path -LiteralPath $Graph)) {
    Invoke-Comparison seal-graph --corpus-seal $Corpus --graph-root $GraphRoot --output $Graph
}
if (!(Test-Path -LiteralPath $Recipe)) {
    Invoke-Comparison pin-model --model-root $E5Root --output $Recipe
}
if (!(Test-Path -LiteralPath $Plan)) {
    Invoke-Comparison plan --corpus-seal $Corpus --questions $Questions --config $Config --output $Plan
}
if (!(Test-Path -LiteralPath $Features)) {
    Invoke-Comparison features --phase calibration --plan $Plan --model-root $NerRoot --cache $Cache --output $Features --allow-local-models
}
if (!(Test-Path -LiteralPath $Index)) {
    Invoke-Comparison index --corpus-seal $Corpus --recipe $Recipe --cache $Cache --config $Config --output $Index --allow-local-models
}
if ($PrepareOnly) { return }

$Mode = 'calibration'
$Options = @()
if ($Smoke) {
    $Mode = 'smoke'
    $Options += '--smoke'
}
if ($Workers -eq 4) {
    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    if ($ReuseSequential) {
        $Options += @('--reuse-sequential', (Join-Path $RunRoot $Mode))
    }
    $Mode += '-4workers'
    $Options += @('--workers', '4')
} elseif ($ReuseSequential) {
    throw '-ReuseSequential requires -Workers 4'
}
if ($StopAfter) { $Options += @('--stop-after', $StopAfter) }
$Run = Join-Path $RunRoot $Mode
Invoke-Comparison run --phase calibration --corpus-seal $Corpus --graph-seal $Graph --recipe $Recipe --plan $Plan --features $Features --index $Index --cache $Cache --config $Config --main-root $MainRoot --output $Run --allow-local-models @Options
Invoke-Comparison report --run $Run
if (!$Smoke) {
    $Frozen = if ($Workers -eq 4) { Join-Path $RunRoot 'frozen-4workers.json' } else { Join-Path $RunRoot 'frozen.json' }
    if (!(Test-Path -LiteralPath $Frozen)) {
        Invoke-Comparison freeze --calibration $Run --output $Frozen
    }
}
