param(
    [ValidateSet("daily", "weekly")]
    [string]$Profile = "daily"
)

$ErrorActionPreference = "Stop"
$Workspace = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Workspace ".conda\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    $Python = "python"
}

$LogDir = Join-Path $Workspace ".agent\self-improvement\scheduler-logs"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$Timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Log = Join-Path $LogDir "$Profile-$Timestamp.log"

Push-Location $Workspace
try {
    & $Python -B -m coding_agent improve cycle --profile $Profile *>&1 | Tee-Object -FilePath $Log
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}

