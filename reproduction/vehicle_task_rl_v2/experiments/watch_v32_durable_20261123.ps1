$ErrorActionPreference = 'Stop'
$runtime = 'D:\vehicle_task_rl_v2_runtime'
$run = Join-Path $runtime 'runs\ppo_v32_counterfactual_durable_20261123_001'
$launch = 'C:\Users\Administrator\Documents\Codex\2026-09-21\new-chat\vehicle_task_rl_v2\experiments\launch_v32_durable_20261123.ps1'
$log = Join-Path $runtime 'runs\ppo_v32_counterfactual_durable_20261123_001_watchdog.log'
$mutex = [System.Threading.Mutex]::new($false, 'Local\CodexV32Durable20261123')
if (-not $mutex.WaitOne(0)) { exit 0 }
try {
    $started = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $attempts = 0
    Add-Content -LiteralPath $log -Value "watchdog started=$started pid=$PID"
    while ($true) {
        $protocolPath = Join-Path $run 'protocol.json'
        $statePath = Join-Path $run 'campaign_state.json'
        if (Test-Path -LiteralPath $protocolPath) {
            $protocol = Get-Content -LiteralPath $protocolPath -Raw | ConvertFrom-Json
            $deadline = [double]$protocol.started_epoch + 96 * 3600
        } else {
            $deadline = $started + 96 * 3600
        }
        if ([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() -ge $deadline) {
            Add-Content -LiteralPath $log -Value "watchdog stopped: fixed deadline exceeded"
            break
        }
        if (Test-Path -LiteralPath $statePath) {
            $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
            if ($state.status -eq 'complete' -or $state.status -eq 'incomplete' -or
                ($state.status -eq 'failed' -and [int]$state.attempts -ge 6)) {
                Add-Content -LiteralPath $log -Value "watchdog stopped: campaign status=$($state.status)"
                break
            }
        }
        try {
            $launcher = Start-Process -FilePath 'powershell.exe' -ArgumentList @(
                '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"' + $launch + '"')
            ) -Wait -PassThru -WindowStyle Hidden
            $code = $launcher.ExitCode
        } catch {
            $code = 1
            Add-Content -LiteralPath $log -Value "watchdog launcher exception=$($_.Exception.Message)"
        }
        $attempts++
        Add-Content -LiteralPath $log -Value "watchdog launcher attempt=$attempts exit_code=$code"
        if (-not (Test-Path -LiteralPath $protocolPath) -and $attempts -eq 6) {
            Add-Content -LiteralPath $log -Value 'watchdog warning: repeated pre-protocol launch failures; retrying until fixed deadline'
        }
        Start-Sleep -Seconds 300
    }
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
