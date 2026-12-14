[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$Estimate,
    [switch]$SmokeTest,
    [switch]$Publish,
    [int]$Threads = 8,
    [int]$ThreadsBatch = 8,
    [int]$ContextSize = 2048,
    [int]$BatchSize = 512,
    [int]$GpuOffload = 0,
    [int]$Parallel = 1,
    [ValidateSet(1,2,4,8)][int]$Workers = 8,
    [string]$LlamaServer
)

$ErrorActionPreference = 'Stop'
if (@($DryRun, $Estimate, $SmokeTest, $Publish).Where({ $_.IsPresent }).Count -gt 1) {
    throw 'Select only one of -DryRun, -Estimate, -SmokeTest and -Publish.'
}
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$Pythons = @('artifacts/.venv-corpus200-ragas/Scripts/python.exe', '.venv/Scripts/python.exe')
$Py = $Pythons | ForEach-Object { Join-Path $Root $_ } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (!$Py) { throw 'Existing research Python environment is missing.' }
$Options = @('--threads', "$Threads", '--threads-batch', "$ThreadsBatch", '--context-size', "$ContextSize",
    '--batch-size', "$BatchSize", '--gpu-offload', "$GpuOffload", '--parallel', "$Parallel", '--workers', "$Workers")
if ($LlamaServer) { $Options += @('--llama-server', $LlamaServer) }
if ($DryRun) { $Options += '--dry-run' }
if ($Estimate) { $Options += '--estimate' }
if ($SmokeTest) { $Options += '--smoke-test' }

$PreviousEncoding = [Console]::OutputEncoding
$PreviousUtf8 = $env:PYTHONUTF8
$PreviousIo = $env:PYTHONIOENCODING
$ThreadVariables = @('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
$PreviousThreads = @{}
Push-Location -LiteralPath $Root
try {
    [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    foreach ($Name in $ThreadVariables) {
        $PreviousThreads[$Name] = [Environment]::GetEnvironmentVariable($Name, 'Process')
        [Environment]::SetEnvironmentVariable($Name, '1', 'Process')
    }
    if ($Publish) {
        & $Py (Join-Path $PSScriptRoot 'publish_hymt3_translation.py')
        exit $LASTEXITCODE
    }
    & $Py (Join-Path $PSScriptRoot 'exp_19_hymt3_translation.py') @Options
    if ($LASTEXITCODE -ne 0 -or $DryRun -or $Estimate -or $SmokeTest) { exit $LASTEXITCODE }
    & $Py (Join-Path $PSScriptRoot 'build_hymt3_translation_report.py')
    exit $LASTEXITCODE
}
finally {
    [Console]::OutputEncoding = $PreviousEncoding
    $env:PYTHONUTF8 = $PreviousUtf8
    $env:PYTHONIOENCODING = $PreviousIo
    foreach ($Name in $PreviousThreads.Keys) {
        [Environment]::SetEnvironmentVariable($Name, $PreviousThreads[$Name], 'Process')
    }
    Pop-Location
}
