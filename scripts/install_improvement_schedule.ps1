param(
    [string]$DailyTime = "02:00",
    [string]$WeeklyTime = "03:00"
)

$ErrorActionPreference = "Stop"
$Workspace = Split-Path -Parent $PSScriptRoot
$Runner = Join-Path $PSScriptRoot "run_improvement.ps1"
$PowerShell = (Get-Command powershell.exe).Source

# Task Scheduler starts a separate process. The Agent's file lock and activity
# markers still prevent overlap with foreground work or another scheduled cycle.
$DailyAction = "`"$PowerShell`" -NoProfile -ExecutionPolicy Bypass -File `"$Runner`" -Profile daily"
$WeeklyAction = "`"$PowerShell`" -NoProfile -ExecutionPolicy Bypass -File `"$Runner`" -Profile weekly"

schtasks /Create /F /TN "CodingAgent-Improvement-Daily" /SC DAILY /ST $DailyTime /TR $DailyAction
schtasks /Create /F /TN "CodingAgent-Improvement-Weekly" /SC WEEKLY /D SUN /ST $WeeklyTime /TR $WeeklyAction

Write-Host "Installed daily analysis and weekly candidate-generation tasks for $Workspace"

