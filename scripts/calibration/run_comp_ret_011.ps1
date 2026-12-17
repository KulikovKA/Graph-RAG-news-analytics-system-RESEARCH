[CmdletBinding()]
param(
    [ValidateSet('All','A','B','C','D')][string]$Stage = 'All',
    [ValidateSet('H0','H1','H2','H3','H4')][string]$Profile,
    [switch]$DryRun,
    [switch]$Probe,
    [switch]$ExportOnnx,
    [switch]$Resume,
    [switch]$AllowMixed,
    [ValidateRange(1,16)][int]$Threads = 8,
    [ValidateRange(1,24)][double]$MaxRssGiB = 24,
    [int]$DmlDeviceId,
    [string]$Python,
    [string]$DmlPython,
    [string]$NpuPython,
    [string]$NpuConfig,
    [string]$Output,
    [string]$Archive,
    [string]$ModelsDir,
    [string]$LlamaServer
)

$ErrorActionPreference = 'Stop'
if (@(@($DryRun, $Probe, $ExportOnnx, $Resume) | Where-Object { $_ }).Count -gt 1) {
    throw 'Select only one of -DryRun, -Probe, -ExportOnnx or -Resume.'
}
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
if (!$Python) {
    $Python = @('artifacts/.venv-corpus200-ragas/Scripts/python.exe', '.venv/Scripts/python.exe') |
        ForEach-Object { Join-Path $Root $_ } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
if (!$Python) { throw 'Existing research Python environment is missing. Specify -Python.' }
$Python = (Resolve-Path -LiteralPath $Python).Path
$Options = @('--stage', $Stage.ToUpperInvariant(), '--torch-threads', "$Threads",
    '--max-rss-gib', $MaxRssGiB.ToString([Globalization.CultureInfo]::InvariantCulture))
if ($Stage -eq 'All') { $Options[1] = 'all' }
if ($DryRun) { $Options += '--dry-run' }
if ($Probe) { $Options += '--probe' }
if ($ExportOnnx) { $Options += '--export-onnx' }
if ($Resume) { $Options += '--resume' }
if ($AllowMixed) { $Options += '--allow-mixed' }
if ($PSBoundParameters.ContainsKey('DmlDeviceId')) { $Options += @('--dml-device-id', "$DmlDeviceId") }
$Paths = [ordered]@{
    'dml-python' = $DmlPython; 'npu-python' = $NpuPython; 'npu-config' = $NpuConfig
    'output' = $Output; 'archive' = $Archive; 'models-dir' = $ModelsDir; 'llama-server' = $LlamaServer
}
foreach ($Name in $Paths.Keys) {
    if ($Paths[$Name]) { $Options += @("--$Name", [IO.Path]::GetFullPath($Paths[$Name])) }
}
if ($Profile) { $Options += @('--profile', $Profile.ToUpperInvariant()) }
$ProcessVars = @{
    PYTHONUTF8 = '1'; PYTHONIOENCODING = 'utf-8'; OMP_NUM_THREADS = "$Threads"
    MKL_NUM_THREADS = "$Threads"; OPENBLAS_NUM_THREADS = "$Threads"; TOKENIZERS_PARALLELISM = 'false'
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
    & $Python (Join-Path $PSScriptRoot 'comp_ret_011.py') @Options
    exit $LASTEXITCODE
}
finally {
    [Console]::OutputEncoding = $PreviousEncoding
    foreach ($Name in $Previous.Keys) {
        [Environment]::SetEnvironmentVariable($Name, $Previous[$Name], 'Process')
    }
    Pop-Location
}
