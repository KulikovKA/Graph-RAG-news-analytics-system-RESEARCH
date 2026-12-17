[CmdletBinding()]
param(
    [switch]$DryRun,
    [ValidateSet('all','validation','generation','retrieval','report')][string]$Phase = 'all',
    [ValidateSet(1,2,4,8)][int]$Workers = 4,
    [string]$Output,
    [string]$Config,
    [string]$Archive,
    [string]$ModelsDir,
    [string]$LlamaServer,
    [string]$ReviewCsv
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$Pythons = @('artifacts/.venv-corpus200-ragas/Scripts/python.exe', '.venv/Scripts/python.exe')
$Py = $Pythons | ForEach-Object { Join-Path $Root $_ } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (!$Py) { throw 'Existing research Python environment is missing.' }
$Options = @('--phase', $Phase, '--workers', "$Workers")
if ($DryRun) { $Options += '--dry-run' }
if ($Output) { $Options += @('--output', $Output) }
if ($Config) { $Options += @('--config', $Config) }
if ($Archive) { $Options += @('--archive', $Archive) }
if ($ModelsDir) { $Options += @('--models-dir', $ModelsDir) }
if ($LlamaServer) { $Options += @('--llama-server', $LlamaServer) }
if ($ReviewCsv) { $Options += @('--review-csv', $ReviewCsv) }
$ProcessVars = @{
    PYTHONUTF8 = '1'; PYTHONIOENCODING = 'utf-8'; OMP_NUM_THREADS = '1'
    MKL_NUM_THREADS = '1'; OPENBLAS_NUM_THREADS = '1'; TOKENIZERS_PARALLELISM = 'false'
}
$Previous = @{}
$PreviousEncoding = [Console]::OutputEncoding
Push-Location -LiteralPath $Root
try {
    foreach ($Name in $ProcessVars.Keys) {
        $Previous[$Name] = [Environment]::GetEnvironmentVariable($Name, 'Process')
        [Environment]::SetEnvironmentVariable($Name, $ProcessVars[$Name], 'Process')
    }
    [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
    & $Py (Join-Path $PSScriptRoot 'comp_ret_010.py') @Options
    exit $LASTEXITCODE
}
finally {
    [Console]::OutputEncoding = $PreviousEncoding
    foreach ($Name in $Previous.Keys) {
        [Environment]::SetEnvironmentVariable($Name, $Previous[$Name], 'Process')
    }
    Pop-Location
}
