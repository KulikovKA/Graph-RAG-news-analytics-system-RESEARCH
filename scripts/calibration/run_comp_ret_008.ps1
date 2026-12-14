[CmdletBinding()]
param(
    [decimal]$MaxCostUsd = 1,
    [int]$Rpm = 10, [int]$Rpd = 100, [int]$Tpm = 8000, [int]$Tpd = 200000,
    [int]$OrgRpm = 10, [int]$OrgRpd = 100, [int]$OrgTpm = 8000, [int]$OrgTpd = 200000,
    [switch]$IndependentQuotas,
    [switch]$DryRun,
    [switch]$Estimate,
    [switch]$Publish
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$Py = Join-Path $Root 'artifacts/.venv-corpus200-ragas/Scripts/python.exe'
$Runner = Join-Path $PSScriptRoot 'exp_18_groq_translation.py'
$Config = Join-Path $env:USERPROFILE 'models/groq-analyst.yaml'
$Output = Join-Path $Root 'artifacts/comparison/COMP-RET-008-GROQ-LATIN'
$Common = @('--output', $Output, '--analyst-config', $Config)
$Budget = $MaxCostUsd.ToString([Globalization.CultureInfo]::InvariantCulture)
$Network = @(
    '--allow-groq', '--max-cost-usd', $Budget, '--max-requests', '1200', '--max-api-tokens', '3000000',
    '--rpm', "$Rpm", '--rpd', "$Rpd", '--tpm', "$Tpm", '--tpd', "$Tpd",
    '--org-rpm', "$OrgRpm", '--org-rpd', "$OrgRpd", '--org-tpm', "$OrgTpm", '--org-tpd', "$OrgTpd"
)
if ($IndependentQuotas) { $Network += '--independent-quotas' }

if (!(Test-Path -LiteralPath $Config -PathType Leaf)) { throw "Отсутствует YAML Analyst $Config" }
Push-Location -LiteralPath $Root
try {
    if ($DryRun -or $Estimate) {
        $Mode = if ($DryRun) { '--dry-run' } else { '--estimate' }
        & $Py $Runner @Common @Network $Mode
        exit $LASTEXITCODE
    }

    if (!(Test-Path -LiteralPath (Join-Path $Output 'translation_complete.json'))) {
        $Resume = @()
        if (Test-Path -LiteralPath (Join-Path $Output 'manifest.json')) { $Resume += '--resume' }
        & $Py $Runner --phase translation @Common @Network @Resume
        if ($LASTEXITCODE -eq 75) {
            Write-Host 'Квота исчерпана. После сброса запустите ту же команду.'
            exit 75
        }
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    & $Py $Runner --phase retrieval @Common --resume
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if (!(Test-Path -LiteralPath (Join-Path $Output 'report/README.md'))) {
        & $Py (Join-Path $PSScriptRoot 'build_groq_translation_report.py') --output $Output
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    if ($Publish) {
        & $Py (Join-Path $PSScriptRoot 'publish_groq_translation.py') --output $Output
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
