# Record the sampler's exit independently, including when it cannot run finally.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Directory,
    [Parameter(Mandatory)][int]$DurationSeconds,
    [Parameter(Mandatory)][int]$IntervalMilliseconds,
    [string]$KeepWslDistribution
)
$ErrorActionPreference = 'Stop'
$launch = [ordered]@{ pid = $PID; sampler_pid = $null; state = 'starting'; exit_code = $null }
function Publish-State {
    $launch.updated_utc = [DateTime]::UtcNow.ToString('o')
    $path = Join-Path $Directory 'watchdog.json'
    $tmp = "$path.tmp"
    $launch | ConvertTo-Json | Out-File -LiteralPath $tmp -Encoding ascii
    Move-Item -LiteralPath $tmp -Destination $path -Force
}
$quote = { param($value) '"' + $value + '"' }
$childArgs = @(
    '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'RemoteSigned',
    '-File', (& $quote (Join-Path $Directory 'sample_gpu_telemetry.ps1')),
    '-DurationSeconds', $DurationSeconds,
    '-IntervalMilliseconds', $IntervalMilliseconds,
    '-OutputPath', (& $quote (Join-Path $Directory 'gpu.csv')),
    '-StopFile', (& $quote (Join-Path $Directory 'stop')),
    '-IdentityPath', (& $quote (Join-Path $Directory 'sampler.json'))
)
if ($KeepWslDistribution) { $childArgs += @('-KeepWslDistribution', (& $quote $KeepWslDistribution)) }
Publish-State
try {
    $child = Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') -ArgumentList $childArgs `
        -RedirectStandardOutput (Join-Path $Directory 'sampler.stdout.log') `
        -RedirectStandardError (Join-Path $Directory 'sampler.stderr.log') `
        -WindowStyle Hidden -PassThru
    # Keep the process handle open so Windows PowerShell can query ExitCode
    # even if the child is terminated externally.
    $null = $child.Handle
    $launch.sampler_pid = $child.Id
    $launch.state = 'sampling'
    while (-not $child.WaitForExit(5000)) { Publish-State }
    $child.WaitForExit()
    $launch.exit_code = $child.ExitCode
    $launch.state = 'sampler_exited'
} catch {
    $launch.state = 'watchdog_error'
    $launch.error = $_.Exception.Message
    throw
} finally {
    Publish-State
}
