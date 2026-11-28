param([switch]$PreflightOnly)
$ErrorActionPreference = 'Stop'
$runtime = 'D:\vehicle_task_rl_v2_runtime'
$repo = 'C:\Users\Administrator\Documents\Codex\2026-09-21\new-chat\vehicle_task_rl_v2'
$run = Join-Path $runtime 'runs\ppo_v32_counterfactual_durable_20261123_001'
$screen = Join-Path $runtime 'runs\ppo_v32_counterfactual_20261122_001\screen_result.json'
$python = Join-Path $runtime 'venv\Scripts\python.exe'
$entry = Join-Path $repo 'experiments\ppo_v32_counterfactual_durable_20261123.py'
$log = Join-Path $run 'watch_amended_144h.log'
$protocol = Get-Content (Join-Path $run 'protocol.json') -Raw | ConvertFrom-Json
$amendment = Get-Content (Join-Path $run 'budget_amendment_20261123.json') -Raw | ConvertFrom-Json
if ([double]$protocol.wall_hours -ne 144.0 -or
    [double]$amendment.new_wall_hours -ne 144.0 -or
    [double]$protocol.started_epoch -ne [double]$amendment.started_epoch -or
    $protocol.identity.source_sha -ne '8c802e94aa0bd82a17af49179201c2d8cf10beb8420317df7e97b78619d09b15') {
    throw 'budget amendment or frozen source identity mismatch'
}
if (-not (Test-Path -LiteralPath $python) -or -not (Test-Path -LiteralPath $screen)) {
    throw 'frozen runtime or TRAIN-only screen is missing'
}
if ($PreflightOnly) {
    Write-Output "preflight pass; original_start=$($protocol.started_epoch); wall_hours=$($protocol.wall_hours)"
    exit 0
}
$env:TEMP = Join-Path $runtime 'tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $runtime 'pip-cache'
$env:CUDA_CACHE_PATH = Join-Path $runtime 'cuda-cache'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = "$repo;$repo\src"
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$mutex = [System.Threading.Mutex]::new($false, 'Local\CodexV32Durable144h20261123')
if (-not $mutex.WaitOne(0)) { exit 0 }
try {
    Add-Content -LiteralPath $log -Value "watchdog started pid=$PID utc=$([DateTime]::UtcNow.ToString('o'))"
    while ($true) {
        $deadline = [double]$protocol.started_epoch + 144 * 3600
        if ([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() -ge $deadline) {
            Add-Content -LiteralPath $log -Value 'watchdog stopped: original-start deadline exceeded'
            break
        }
        $statePath = Join-Path $run 'campaign_state.json'
        if (Test-Path -LiteralPath $statePath) {
            $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
            if ($state.status -eq 'complete' -or $state.status -eq 'incomplete' -or
                ($state.status -eq 'failed' -and [int]$state.attempts -ge 6)) {
                Add-Content -LiteralPath $log -Value "watchdog stopped: campaign status=$($state.status)"
                break
            }
        }
        $tag = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
        $stdout = Join-Path $runtime "runs\ppo_v32_counterfactual_durable_20261123_001_amended_$tag.stdout.log"
        $stderr = Join-Path $runtime "runs\ppo_v32_counterfactual_durable_20261123_001_amended_$tag.stderr.log"
        $arguments = @('-u', $entry, '--run-root', $run, '--screen-path', $screen,
                       '--wall-hours', '144', '--device', 'cuda')
        try {
            $child = Start-Process -FilePath $python -ArgumentList $arguments -Wait -PassThru `
                -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr
            Add-Content -LiteralPath $log -Value "attempt=$tag actual_pid=$($child.Id) exit_code=$($child.ExitCode) stdout=$stdout stderr=$stderr"
        } catch {
            Add-Content -LiteralPath $log -Value "attempt=$tag launch_exception=$($_.Exception.Message)"
        }
        Start-Sleep -Seconds 300
    }
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
