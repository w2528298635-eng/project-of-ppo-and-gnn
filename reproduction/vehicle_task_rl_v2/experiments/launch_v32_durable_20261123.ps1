$ErrorActionPreference = 'Stop'
$runtime = 'D:\vehicle_task_rl_v2_runtime'
$repo = 'C:\Users\Administrator\Documents\Codex\2026-09-21\new-chat\vehicle_task_rl_v2'
$run = Join-Path $runtime 'runs\ppo_v32_counterfactual_durable_20261123_001'
$screen = Join-Path $runtime 'runs\ppo_v32_counterfactual_20261122_001\screen_result.json'
$log = Join-Path $runtime 'runs\ppo_v32_counterfactual_durable_20261123_001_launcher.log'
$python = Join-Path $runtime 'venv\Scripts\python.exe'
$entry = Join-Path $repo 'experiments\ppo_v32_counterfactual_durable_20261123.py'
$env:TEMP = Join-Path $runtime 'tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $runtime 'pip-cache'
$env:CUDA_CACHE_PATH = Join-Path $runtime 'cuda-cache'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = "$repo;$repo\src"
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

if (-not (Test-Path -LiteralPath $python)) { throw 'D: Python runtime is missing' }
if (-not (Test-Path -LiteralPath $screen)) { throw 'frozen TRAIN screen gate is missing' }
$statePath = Join-Path $run 'campaign_state.json'
if (Test-Path -LiteralPath $statePath) {
    $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    if ($state.status -eq 'complete' -or $state.status -eq 'incomplete' -or
        ($state.status -eq 'failed' -and [int]$state.attempts -ge 6)) {
        exit 0
    }
}

Set-Location -LiteralPath $repo
$stamp = (Get-Date).ToUniversalTime().ToString('o')
Add-Content -LiteralPath $log -Value "scheduler attempt started=$stamp host_pid=$PID"
$tag = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ')
$stdout = Join-Path $runtime "runs\ppo_v32_counterfactual_durable_20261123_001_attempt_$tag.stdout.log"
$stderr = Join-Path $runtime "runs\ppo_v32_counterfactual_durable_20261123_001_attempt_$tag.stderr.log"
$arguments = @('-u', $entry, '--run-root', $run, '--screen-path', $screen,
               '--wall-hours', '96', '--device', 'cuda')
$child = Start-Process -FilePath $python -ArgumentList $arguments -Wait -PassThru `
    -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr
$code = $child.ExitCode
$stamp = (Get-Date).ToUniversalTime().ToString('o')
Add-Content -LiteralPath $log -Value "scheduler attempt ended=$stamp actual_pid=$($child.Id) exit_code=$code stdout=$stdout stderr=$stderr"
exit $code
