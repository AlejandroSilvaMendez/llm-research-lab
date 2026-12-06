# Start the GPU sampler once per run as an independent user process (no admin rights).
#
# The sampler is created through the documented Win32_Process.Create CIM method, so its parent
# is the WMI provider host and not the agent, terminal or app that asked for it: closing those
# does not end it. It runs as the same user, without elevation, services, scheduled tasks or
# changes to the machine or user execution policy. The child receives the process-scoped
# RemoteSigned policy, authorized by the owner for this sampler in FASE 06: the local copy runs,
# unsigned downloaded scripts stay blocked, and nothing persists after the process ends.
#
# The script is copied into the run's telemetry directory and its SHA-256 is recorded, so the
# running sampler does not depend on the WSL checkout. Stop it with the stop file it reports.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$TelemetryDirectory,
    [ValidateRange(60, 21600)][int]$DurationSeconds = 21600,
    [ValidateRange(200, 10000)][int]$IntervalMilliseconds = 1000,
    [string]$KeepWslDistribution = 'Ubuntu-24.04',
    [switch]$NoWslKeepalive,
    [ValidateRange(5, 120)][int]$StartupTimeoutSeconds = 30
)
$ErrorActionPreference = 'Stop'

$directory = New-Item -ItemType Directory -Force -Path $TelemetryDirectory
$csv = Join-Path $directory.FullName 'gpu.csv'
$stop = Join-Path $directory.FullName 'stop'
$watchdogPath = Join-Path $directory.FullName 'watchdog.json'
$identityPath = Join-Path $directory.FullName 'sampler.json'
$launchPath = Join-Path $directory.FullName 'launch.json'
foreach ($path in @($csv, $stop, $identityPath, $watchdogPath)) {
    if (Test-Path -LiteralPath $path) { throw "Telemetry directory already used: $path exists" }
}
$source = Join-Path $PSScriptRoot 'sample_gpu_telemetry.ps1'
$script = Join-Path $directory.FullName 'sample_gpu_telemetry.ps1'
Copy-Item -LiteralPath $source -Destination $script
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $script).Hash.ToLowerInvariant()

$watchdog = Join-Path $directory.FullName 'watch_gpu_sampler.ps1'
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'watch_gpu_sampler.ps1') -Destination $watchdog
$arguments = @(
    '-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-ExecutionPolicy', 'RemoteSigned',
    '-File', "`"$watchdog`"", '-Directory', "`"$($directory.FullName)`"",
    '-DurationSeconds', $DurationSeconds, '-IntervalMilliseconds', $IntervalMilliseconds
)
if (-not $NoWslKeepalive) { $arguments += @('-KeepWslDistribution', "`"$KeepWslDistribution`"") }
$powershell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$commandLine = "`"$powershell`" " + ($arguments -join ' ')
# Every path is absolute. CurrentDirectory is omitted: WMI rejected a per-user directory with
# code 8 on this host.
$created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $commandLine
}
if ($created.ReturnValue -ne 0) { throw "Win32_Process.Create failed with code $($created.ReturnValue)" }
$watchdogPid = [int]$created.ProcessId
$samplerPid = $null

# Ready means the process is alive and has written at least one data line.
$deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
$ready = $false
while ((Get-Date) -lt $deadline) {
    if (-not (Get-Process -Id $watchdogPid -ErrorAction SilentlyContinue)) { break }
    if ((Test-Path -LiteralPath $csv) -and ((Get-Content -LiteralPath $csv -TotalCount 2).Count -ge 2)) {
        $samplerPid = try { [int](Get-Content -LiteralPath $identityPath -Raw |
            ConvertFrom-Json).pid } catch { $null }
        if ($samplerPid -and (Get-Process -Id $samplerPid -ErrorAction SilentlyContinue)) {
            $ready = $true
            break
        }
    }
    Start-Sleep -Milliseconds 250
}
$process = Get-CimInstance Win32_Process -Filter "ProcessId=$watchdogPid"
$parent = if ($process) { Get-CimInstance Win32_Process -Filter "ProcessId=$($process.ParentProcessId)" }
$drive = $csv.Substring(0, 1).ToLowerInvariant()
$wslCsv = "/mnt/$drive/" + $csv.Substring(3).Replace('\', '/')
$launch = [ordered]@{
    launched_utc = (Get-Date).ToUniversalTime().ToString('o')
    ready = $ready
    sampler_pid = $samplerPid
    watchdog_pid = $watchdogPid
    watchdog = $watchdogPath
    parent_name = if ($parent) { $parent.Name } else { $null }
    script_sha256 = $hash
    duration_seconds = $DurationSeconds
    csv_windows = $csv
    csv_wsl = $wslCsv
    stop_file = $stop
    identity = $identityPath
    wsl_keepalive = -not $NoWslKeepalive
}
($launch | ConvertTo-Json) | Out-File -FilePath $launchPath -Encoding ascii
$launch | ConvertTo-Json
if (-not $ready) {
    if (Test-Path -LiteralPath $identityPath) { Get-Content -LiteralPath $identityPath | Write-Warning }
    throw 'The sampler did not produce a sample in time'
}
