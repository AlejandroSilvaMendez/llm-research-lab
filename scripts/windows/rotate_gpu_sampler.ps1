# Rotate only the approved local sampler. Consumers follow active.pointer.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$TelemetryDirectory,
    [ValidateRange(60,21600)][int]$SamplerSeconds = 21600,
    [ValidateRange(45,300)][int]$OverlapSeconds = 300,
    [ValidateRange(60,86400)][int]$RunSeconds = 86400
)
$ErrorActionPreference = 'Stop'
if ($SamplerSeconds -le $OverlapSeconds) { throw 'Sampling duration must exceed rotation overlap' }
$root = (New-Item -ItemType Directory -Force -Path $TelemetryDirectory).FullName
$pointer = Join-Path $root 'active.pointer'
$stop = Join-Path $root 'stop'
$clock = [Diagnostics.Stopwatch]::StartNew()
$started = @()
$old = $null
$owner = [IO.File]::Open((Join-Path $root 'rotation.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    if ((Test-Path -LiteralPath $pointer) -or (Test-Path -LiteralPath $stop)) {
        throw 'Use a fresh directory for the telemetry rotation'
    }
    for ($index = 1; $clock.Elapsed.TotalSeconds -lt $RunSeconds; $index++) {
        if (Test-Path -LiteralPath $stop) { break }
        $name = "sampler-$index"
        $folder = Join-Path $root $name
        $started += $folder
        $launchAt = $clock.Elapsed.TotalSeconds
        & (Join-Path $PSScriptRoot 'start_gpu_sampler.ps1') -TelemetryDirectory $folder `
            -DurationSeconds $SamplerSeconds -NoWslKeepalive | Out-Null
        $csv = Join-Path $folder 'gpu.csv'
        $fresh = $false
        while ($clock.Elapsed.TotalSeconds -lt ($launchAt + $OverlapSeconds - 3)) {
            if (Test-Path -LiteralPath $stop) { break }
            $rows = @(Import-Csv -LiteralPath $csv | Select-Object -Last 34)
            if ($rows.Count -ge 31) {
                $first = [DateTimeOffset]::Parse($rows[0].utc)
                $last = [DateTimeOffset]::Parse($rows[-1].utc)
                $age = ([DateTimeOffset]::UtcNow - $last).TotalSeconds
                $unsafe = @($rows | Where-Object {
                    $t = [double]::Parse($_.temperature_c, [Globalization.CultureInfo]::InvariantCulture)
                    [double]::IsNaN($t) -or [double]::IsInfinity($t) -or $t -lt 5 -or $t -ge 75
                })
                if (($last - $first).TotalSeconds -ge 30 -and $age -ge 0 -and $age -le 3 -and !$unsafe) {
                    $fresh = $true
                    break
                }
            }
            Start-Sleep -Seconds 1
        }
        if (Test-Path -LiteralPath $stop) { break }
        if (!$fresh) { throw 'Replacement sampler lacks a fresh and safe 30-second history' }
        $temp = Join-Path $root ("pointer-$PID.tmp")
        [IO.File]::WriteAllText($temp, "$name/gpu.csv", [Text.Encoding]::ASCII)
        if (Test-Path -LiteralPath $pointer) {
            [IO.File]::Replace($temp, $pointer, (Join-Path $root "previous-$index.pointer"))
        } else {
            [IO.File]::Move($temp, $pointer)
        }
        if ($old) { New-Item -ItemType File -Path (Join-Path $old 'stop') -Force | Out-Null }
        $old = $folder
        while ($clock.Elapsed.TotalSeconds -lt [Math]::Min($RunSeconds, $launchAt + $SamplerSeconds - $OverlapSeconds)) {
            if (Test-Path -LiteralPath $stop) { break }
            Start-Sleep -Seconds 1
        }
    }
} finally {
    if ($started.Count -gt 0) {
        Remove-Item -LiteralPath $pointer -ErrorAction SilentlyContinue
        foreach ($folder in $started) {
            if (Test-Path -LiteralPath $folder) {
                New-Item -ItemType File -Path (Join-Path $folder 'stop') -Force | Out-Null
            }
        }
    }
    $owner.Dispose()
}
