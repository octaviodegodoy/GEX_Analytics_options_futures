#Requires -Version 5.0
<#
.SYNOPSIS
    Register the RTD open-interest export as a Windows scheduled task.

.DESCRIPTION
    rtd_oi_export_task.xml is a template: it carries REPLACE_USER instead of an
    account, and it is stored as plain text so it stays readable in diffs.
    schtasks will not take it in that form -- it requires UTF-16 and rejects
    UTF-8 with "unable to switch the encoding", or a UTF-8 BOM with "incorrect
    document syntax". This script does both steps and then verifies the result,
    because several of the settings fail silently rather than loudly:

      * LogonType must stay InteractiveToken. RTD does not deliver under
        Session 0, so a task set to "run whether the user is logged on or not"
        registers happily and then exports empty values forever.
      * The repetition interval and duration are easy to lose when a task is
        edited with schtasks /Change, which prompts for a password it does not
        need for this logon type.

.PARAMETER Interval
    ISO 8601 repetition interval, e.g. PT5M. Open interest settles once a day,
    so the repeats are retries rather than refreshes.

.PARAMETER Duration
    ISO 8601 window the repetition runs for, e.g. PT15M.

.PARAMETER TaskName
    Task path. Defaults to GEX\RTD_OI_Export.

.PARAMETER User
    Account to run as. Defaults to the current interactive user.
#>
[CmdletBinding()]
param(
    [string] $Interval = $null,
    [string] $Duration = $null,
    [string] $TaskName = 'GEX\RTD_OI_Export',
    [string] $User = "$env:USERDOMAIN\$env:USERNAME"
)

$ErrorActionPreference = 'Stop'

$scriptDir = $PSScriptRoot
$template  = Join-Path $scriptDir 'rtd_oi_export_task.xml'
if (-not (Test-Path $template)) {
    Write-Error "Template not found: $template"
    exit 2
}

$xml = Get-Content $template -Raw
if ($xml -notmatch 'REPLACE_USER') {
    Write-Warning "Template has no REPLACE_USER placeholder; registering as-is."
}
$xml = $xml.Replace('REPLACE_USER', $User)

foreach ($pair in @(@('Interval', $Interval), @('Duration', $Duration))) {
    $tag, $val = $pair
    if (-not $val) { continue }
    if ($val -notmatch '^PT\d+[HM]$') {
        Write-Error "$tag must look like PT1H or PT15M, got '$val'"
        exit 2
    }
    $xml = $xml -replace "<$tag>PT[^<]+</$tag>", "<$tag>$val</$tag>"
}

# schtasks requires UTF-16; a BOM is expected there, unlike the UTF-8 case.
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) 'rtd_oi_export_task_register.xml'
[System.IO.File]::WriteAllText($tmp, $xml, [System.Text.UnicodeEncoding]::new($false, $true))

Write-Host "[task] Registering $TaskName as $User"
schtasks /Create /TN $TaskName /XML $tmp /F
if ($LASTEXITCODE -ne 0) {
    Write-Error "schtasks failed with exit code $LASTEXITCODE"
    Remove-Item $tmp -Force -ErrorAction SilentlyContinue
    exit $LASTEXITCODE
}
Remove-Item $tmp -Force -ErrorAction SilentlyContinue

# ---- verify, rather than trust the SUCCESS line ----
$detail = schtasks /Query /TN $TaskName /V /FO LIST
$logonMode = ($detail | Select-String 'Logon Mode').Line
$repeat    = ($detail | Select-String 'Repeat: Every').Line
$duration  = ($detail | Select-String 'Repeat: Until: Duration').Line
$nextRun   = ($detail | Select-String 'Next Run Time').Line

Write-Host ""
Write-Host "[task] " -NoNewline; Write-Host $nextRun.Trim()
Write-Host "[task] " -NoNewline; Write-Host $repeat.Trim()
Write-Host "[task] " -NoNewline; Write-Host $duration.Trim()
Write-Host "[task] " -NoNewline; Write-Host $logonMode.Trim()

$problems = @()
if ($logonMode -notmatch 'Interactive') {
    $problems += "LogonType is not interactive -- RTD will return empty values under Session 0."
}
if ($repeat -match '0 Hour\(s\), 0 Minute\(s\)') {
    $problems += "No repetition interval registered."
}
if ($problems.Count) {
    Write-Host ""
    foreach ($p in $problems) { Write-Warning $p }
    exit 1
}

Write-Host ""
Write-Host "[task] Registered and verified. Each run appends to logs\rtd_task.log."
exit 0
