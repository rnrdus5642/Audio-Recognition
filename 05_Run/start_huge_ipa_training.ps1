[CmdletBinding()]
param([switch]$Status, [switch]$Pause, [switch]$Resume)
$ErrorActionPreference = 'Stop'
if (([int]$Status.IsPresent + [int]$Pause.IsPresent + [int]$Resume.IsPresent) -gt 1) {
    throw 'Use only one of -Status, -Pause or -Resume.'
}
$projectRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path
if ([System.IO.Path]::GetPathRoot($projectRoot) -ne 'C:\') { throw 'C-drive project only.' }
$trialRoot = Join-Path $projectRoot '04_Models_and_Experiments\hubert-huge-ipa-20261214'
$runRoot = Join-Path $trialRoot 'main'
$trainerPath = Join-Path $trialRoot 'code\train.py'
$watcherPath = Join-Path $projectRoot '01_Project\python\tools\child_ipa_finetune\comparison_watch.py'
$pythonPath = Join-Path $projectRoot '01_Project\.venv-gpu\Scripts\python.exe'
$active = $null
$ownerPath = Join-Path $runRoot 'owner.json'
if (Test-Path -LiteralPath $ownerPath) {
    $owner = Get-Content -LiteralPath $ownerPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $candidate = Get-CimInstance Win32_Process -Filter "ProcessId = $($owner.pid)" -ErrorAction SilentlyContinue
    if ($candidate -and $candidate.CommandLine -and $candidate.CommandLine.Contains($trainerPath)) { $active = $candidate }
}
if ($Status) {
    if ($active) { Write-Output "Huge IPA training PID: $($active.ProcessId)" }
    else { Write-Output 'No active Huge IPA training process.' }
    $progressPath = Join-Path $runRoot 'progress.json'
    if (Test-Path -LiteralPath $progressPath) { Get-Content -LiteralPath $progressPath -Raw -Encoding UTF8 }
    return
}
$pausePath = Join-Path $runRoot 'pause.request'
if ($Pause) {
    if (-not $active) { throw 'No active training process to pause.' }
    [System.IO.File]::WriteAllText($pausePath, (Get-Date -Format o), [System.Text.UTF8Encoding]::new($false))
    Write-Output 'Pause requested; the current update or evaluation cursor will be saved.'
    return
}
if ($active) { throw "Already running (PID $($active.ProcessId))." }
if (Test-Path -LiteralPath (Join-Path $runRoot 'result.json')) { throw 'This experiment has completed.' }
$proofPath = Join-Path $trialRoot 'preflight.json'
if (-not (Test-Path -LiteralPath $proofPath)) { throw 'Run the GPU preflight first.' }
$proof = Get-Content -LiteralPath $proofPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($proof.status -ne 'passed') { throw 'GPU preflight has not passed.' }
if ($Resume -and (Test-Path -LiteralPath $pausePath)) { Remove-Item -LiteralPath $pausePath }
if (Test-Path -LiteralPath (Join-Path $runRoot 'failure.json')) {
    throw 'Inspect failure.json and archive the diagnosed failure before resuming.'
}
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '8'
$env:MKL_NUM_THREADS = '8'
$stamp = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0,6)
$arguments = @('-B','-X','utf8','-u',('"' + $trainerPath + '"'))
if ($Resume) { $arguments += '--resume' }
$stdoutPath = Join-Path $runRoot "launcher-$stamp.out.log"
$stderrPath = Join-Path $runRoot "launcher-$stamp.err.log"
$process = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
[pscustomobject]@{pid=$process.Id; started=(Get-Date -Format o); stdout=$stdoutPath; stderr=$stderrPath} |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runRoot 'launcher.json') -Encoding UTF8
Write-Output "Started hidden Huge IPA training: launcher PID $($process.Id)."
$reportRoot = Join-Path $runRoot 'reporting'
$reportConfig = Join-Path $reportRoot 'config.json'
$watcherActive = $false
$watcherOwner = Join-Path $reportRoot 'owner.json'
if (Test-Path -LiteralPath $watcherOwner) {
    $saved = Get-Content -LiteralPath $watcherOwner -Raw -Encoding UTF8 | ConvertFrom-Json
    $candidate = Get-CimInstance Win32_Process -Filter "ProcessId = $($saved.pid)" -ErrorAction SilentlyContinue
    $watcherActive = $candidate -and $candidate.CommandLine -and $candidate.CommandLine.Contains($watcherPath)
}
if ((Test-Path -LiteralPath $reportConfig) -and -not $watcherActive) {
    $watchArguments = @('-B','-X','utf8','-u',('"' + $watcherPath + '"'),'--config',('"' + $reportConfig + '"'))
    $watcher = Start-Process -FilePath $pythonPath -ArgumentList $watchArguments -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $reportRoot "$stamp.out.log") -RedirectStandardError (Join-Path $reportRoot "$stamp.err.log") -PassThru
    Write-Output "Result watcher launcher PID: $($watcher.Id)."
}
Write-Output "Progress: $(Join-Path $runRoot 'progress.json')"
