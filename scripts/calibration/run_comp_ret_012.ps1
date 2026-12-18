[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$Resume,
    [string]$Python,
    [string]$Output,
    [string]$HardwareRun,
    [string]$ModelsDir,
    [string]$LlamaServer
)
$ErrorActionPreference = 'Stop'
if ($DryRun -and $Resume) { throw 'Choose DryRun or Resume.' }
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
if (!$Python) { $Python = Join-Path $Root 'artifacts/.venv-corpus200-ragas/Scripts/python.exe' }
$Python = (Resolve-Path -LiteralPath $Python).Path
$Options = @()
if ($DryRun) { $Options += '--dry-run' }
if ($Resume) { $Options += '--resume' }
$Paths = [ordered]@{'output' = $Output; 'hardware-run' = $HardwareRun; 'models-dir' = $ModelsDir; 'llama-server' = $LlamaServer}
foreach ($Name in $Paths.Keys) {
    if ($Paths[$Name]) { $Options += @("--$Name", [IO.Path]::GetFullPath($Paths[$Name])) }
}
$ProcessVars = @{PYTHONUTF8='1'; PYTHONIOENCODING='utf-8'; OMP_NUM_THREADS='8'; MKL_NUM_THREADS='8';
    OPENBLAS_NUM_THREADS='8'; TOKENIZERS_PARALLELISM='false'}
$Onnx = Join-Path $Root 'artifacts/.comp-ret-011-onnx'
if (Test-Path -LiteralPath $Onnx) { $ProcessVars['PYTHONPATH'] = "$Onnx;$env:PYTHONPATH" }
$Previous = @{}
Push-Location -LiteralPath $Root
try {
    foreach ($Name in $ProcessVars.Keys) {
        $Previous[$Name] = [Environment]::GetEnvironmentVariable($Name, 'Process')
        [Environment]::SetEnvironmentVariable($Name, $ProcessVars[$Name], 'Process')
    }
    & $Python (Join-Path $PSScriptRoot 'comp_ret_012.py') @Options
    exit $LASTEXITCODE
}
finally {
    foreach ($Name in $Previous.Keys) { [Environment]::SetEnvironmentVariable($Name, $Previous[$Name], 'Process') }
    Pop-Location
}
