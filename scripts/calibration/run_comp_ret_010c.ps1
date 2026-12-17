[CmdletBinding()]
param(
    [switch]$DryRun,
    [ValidateSet(1,2,4,8)][int]$Workers = 4,
    [string]$Output,
    [string]$Archive,
    [string]$Archive010
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$Pythons = @('artifacts/.venv-corpus200-ragas/Scripts/python.exe', '.venv/Scripts/python.exe')
$Py = $Pythons | ForEach-Object { Join-Path $Root $_ } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (!$Py) { throw 'Existing research Python environment is missing.' }
$Options = @('--workers', "$Workers", '--max-rss-gib', '24', '--torch-threads', '1')
if ($DryRun) { $Options += '--dry-run' }
if ($Output) { $Options += @('--output', $Output) }
if ($Archive) { $Options += @('--archive', $Archive) }
if ($Archive010) { $Options += @('--archive-010', $Archive010) }
$ProcessVars = @{
    PYTHONUTF8 = '1'; PYTHONIOENCODING = 'utf-8'; OMP_NUM_THREADS = '1'
    MKL_NUM_THREADS = '1'; OPENBLAS_NUM_THREADS = '1'; TOKENIZERS_PARALLELISM = 'false'
}
$Previous = @{}
$PreviousEncoding = [Console]::OutputEncoding
Push-Location -LiteralPath $Root
try {
    foreach ($Name in $ProcessVars.Keys) {
        $Previous[$Name] = [Environment]::GetEnvironmentVariable([string]$Name, [EnvironmentVariableTarget]::Process)
        [Environment]::SetEnvironmentVariable([string]$Name, [string]$ProcessVars[$Name], [EnvironmentVariableTarget]::Process)
    }
    [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
    & $Py (Join-Path $PSScriptRoot 'comp_ret_010c.py') @Options
    exit $LASTEXITCODE
}
finally {
    [Console]::OutputEncoding = $PreviousEncoding
    foreach ($Name in $Previous.Keys) {
        [Environment]::SetEnvironmentVariable([string]$Name, [string]$Previous[$Name], [EnvironmentVariableTarget]::Process)
    }
    Pop-Location
}
