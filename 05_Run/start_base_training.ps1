[CmdletBinding()]
param(
    [ValidateSet('hubert-base-jamo-20261125','hubert-base-jamo-extended-20261126')]
    [string]$ExperimentName = 'hubert-base-jamo-20261125',
    [switch]$Resume,
    [switch]$Status,
    [switch]$Pause
)
$ErrorActionPreference = 'Stop'
if (([int]$Resume.IsPresent + [int]$Status.IsPresent + [int]$Pause.IsPresent) -gt 1) {
    throw 'Use only one of -Resume, -Status or -Pause.'
}
$projectRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path
if ([System.IO.Path]::GetPathRoot($projectRoot) -ne 'C:\') {
    throw 'This launcher is restricted to the C-drive project.'
}
$experimentName = $ExperimentName
$trainingRoot = Join-Path $projectRoot "04_Models_and_Experiments\$experimentName"
$runRoot = Join-Path $trainingRoot 'main'
$progressPath = Join-Path $runRoot 'progress.json'
$ownerPath = Join-Path $runRoot 'owner.json'
$trainerPath = Join-Path $trainingRoot 'code\train.py'
if ($experimentName -eq 'hubert-base-jamo-extended-20261126') {
    $trainerPath = Join-Path $trainingRoot 'code\extend_train.py'
}
$pythonPath = Join-Path $projectRoot '01_Project\.venv-gpu\Scripts\python.exe'
$pausePath = Join-Path $runRoot 'pause.request'
$active = $null
if (Test-Path -LiteralPath $ownerPath) {
    $owner = Get-Content -LiteralPath $ownerPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $candidate = Get-CimInstance Win32_Process -Filter "ProcessId = $($owner.pid)" -ErrorAction SilentlyContinue
    if ($candidate -and $candidate.CommandLine -and $candidate.CommandLine.Contains($trainerPath)) {
        $active = $candidate
    }
}
if ($Status) {
    if ($active) { Write-Output "HuBERT Base training process: $($active.ProcessId)" }
    else { Write-Output 'No active HuBERT Base training process.' }
    if (Test-Path -LiteralPath $progressPath) {
        Get-Content -LiteralPath $progressPath -Raw -Encoding UTF8 | ConvertFrom-Json |
            Select-Object updated,status,stage,pid,total_updates,head_updates,joint_updates,train_hours,
                completed_equivalents,elapsed_seconds,cuda_allocated_gib,cuda_reserved_gib,last_update | Format-List
    }
    return
}
if ($Pause) {
    if (-not $active) { throw 'No active HuBERT Base training process to pause.' }
    [System.IO.File]::WriteAllText($pausePath, (Get-Date -Format o), [System.Text.UTF8Encoding]::new($false))
    Write-Output 'Pause requested. The trainer saves at the next update or evaluation boundary.'
    return
}
if ($active) { throw "Training is already running (PID $($active.ProcessId)). Use -Status." }
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'The project GPU Python environment is missing.' }
if (-not (Test-Path -LiteralPath $trainerPath)) { throw 'Prepare the isolated Base experiment before starting.' }
$proofPath = Join-Path $trainingRoot 'preflight.json'
if (-not (Test-Path -LiteralPath $proofPath)) { throw 'Complete the Base GPU preflight before launching.' }
$proof = Get-Content -LiteralPath $proofPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($proof.status -ne 'passed') { throw 'The Base GPU preflight has not passed.' }
if ($experimentName -eq 'hubert-base-jamo-extended-20261126') {
    $forkProofPath = Join-Path $trainingRoot 'fork-verification.json'
    if (-not (Test-Path -LiteralPath $forkProofPath)) { throw 'Verify the parent checkpoint fork before launching.' }
    $forkProof = Get-Content -LiteralPath $forkProofPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($forkProof.status -ne 'passed' -or $forkProof.contract_id -ne $proof.contract_id) {
        throw 'The extension fork does not match the verified training contract.'
    }
}
$checkpointRoot = Join-Path $runRoot 'checkpoints'
$receipts = @(Get-ChildItem -LiteralPath $checkpointRoot -Filter 'ckpt-*.pt.json' -File -ErrorAction SilentlyContinue)
if ($receipts.Count -and -not $Resume) { throw 'This run has checkpoints. Use -Resume.' }
if ($Resume -and -not $receipts.Count) { throw 'There is no committed checkpoint to resume.' }
if (Test-Path -LiteralPath $progressPath) {
    $progress = Get-Content -LiteralPath $progressPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($progress.status -eq 'complete') { throw 'This experiment has already completed.' }
    if ($progress.status -eq 'needs_diagnosis') { throw 'Inspect the failed validation before resuming.' }
}
New-Item -ItemType Directory -Path $runRoot -Force | Out-Null
if ($Resume -and (Test-Path -LiteralPath $pausePath)) { Remove-Item -LiteralPath $pausePath }
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '8'
$env:MKL_NUM_THREADS = '8'
$stamp = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0,6)
$stdoutPath = Join-Path $runRoot "launcher-$stamp.out.log"
$stderrPath = Join-Path $runRoot "launcher-$stamp.err.log"
$arguments = @('-B','-X','utf8','-u',('"' + $trainerPath + '"'),'--name','main')
if ($Resume) { $arguments += '--resume' }
$trainingProcess = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
[pscustomobject]@{
    launcher_pid = $trainingProcess.Id
    started = Get-Date -Format o
    resumed = $Resume.IsPresent
    stdout = $stdoutPath
    stderr = $stderrPath
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runRoot 'launcher.json') -Encoding UTF8
Write-Output "Started hidden HuBERT Base training launcher PID $($trainingProcess.Id)."
Write-Output "Progress: $progressPath"
Write-Output "Logs: $stdoutPath"
Write-Output 'Use -Status to verify progress, -Pause to save and stop, and -Resume to continue.'
if (Test-Path -LiteralPath (Join-Path $runRoot 'reporting\config.json')) {
    try { & (Join-Path $PSScriptRoot 'start_training_reports.ps1') -ExperimentName $experimentName }
    catch { Write-Warning "Training started, but the result watcher needs attention: $_" }
}
