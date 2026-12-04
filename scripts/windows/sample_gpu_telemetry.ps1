# Read-only GPU sensor sampling through the WDDM adapter performance query (no admin rights).
# A reading of 0 (sensor unavailable) is never written: the trainer then sees stale telemetry
# and stops with a checkpoint. -IdentityPath records the process, its end and the reason.
# -KeepWslDistribution holds one wsl.exe client open while sampling, so that the distribution
# stays up when no other client is attached; it is stopped when sampling ends.
[CmdletBinding()]
param(
    [string]$AdapterName = 'Radeon RX 9060 XT',
    [ValidateRange(1, 21600)][int]$DurationSeconds = 60,
    [ValidateRange(200, 10000)][int]$IntervalMilliseconds = 1000,
    [string]$OutputPath,
    [string]$StopFile,
    [string]$IdentityPath,
    [string]$KeepWslDistribution
)
$ErrorActionPreference = 'Stop'
$identity = [ordered]@{
    pid = $PID
    started_utc = (Get-Date).ToUniversalTime().ToString('o')
    duration_seconds = $DurationSeconds
    interval_ms = $IntervalMilliseconds
    output = $OutputPath
    stop_file = $StopFile
    keepalive_pid = $null
    samples = 0
    skipped_zero_readings = 0
    last_valid_utc = $null
    updated_utc = $null
    ended_utc = $null
    end_reason = 'running'
}
function Write-Identity {
    if ($IdentityPath) {
        $identity.updated_utc = [DateTime]::UtcNow.ToString('o')
        $temporary = "$IdentityPath.tmp"
        ($identity | ConvertTo-Json) | Out-File -FilePath $temporary -Encoding ascii
        Move-Item -LiteralPath $temporary -Destination $IdentityPath -Force
    }
}
Write-Identity

Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

public static class WddmSensors
{
    [StructLayout(LayoutKind.Sequential)]
    struct AdapterInfo { public uint Handle; public uint LuidLow; public int LuidHigh; public uint Sources; public int Precise; }
    [StructLayout(LayoutKind.Sequential)]
    struct EnumAdapters { public uint Count; public IntPtr Adapters; }
    [StructLayout(LayoutKind.Sequential)]
    struct QueryInfo { public uint Handle; public int Type; public IntPtr Data; public uint Size; }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct RegistryInfo
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)] public string Adapter;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)] public string Bios;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)] public string Dac;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)] public string Chip;
    }
    [StructLayout(LayoutKind.Sequential)]
    public struct PerfData
    {
        public uint PhysicalAdapterIndex;
        public ulong MemoryFrequency;
        public ulong MaxMemoryFrequency;
        public ulong MaxMemoryFrequencyOC;
        public ulong MemoryBandwidth;
        public ulong PcieBandwidth;
        public uint FanRpm;
        public uint PowerTenthsPercent;
        public uint TemperatureDeciCelsius;
        public byte PowerStateOverride;
    }

    [DllImport("gdi32.dll")] static extern int D3DKMTEnumAdapters2(ref EnumAdapters args);
    [DllImport("gdi32.dll")] static extern int D3DKMTQueryAdapterInfo(ref QueryInfo args);

    static bool Query<T>(uint handle, int type, ref T value) where T : struct
    {
        int size = Marshal.SizeOf(typeof(T));
        IntPtr buffer = Marshal.AllocHGlobal(size);
        try
        {
            Marshal.StructureToPtr(value, buffer, false);
            QueryInfo query = new QueryInfo { Handle = handle, Type = type, Data = buffer, Size = (uint)size };
            if (D3DKMTQueryAdapterInfo(ref query) != 0) return false;
            value = (T)Marshal.PtrToStructure(buffer, typeof(T));
            return true;
        }
        finally { Marshal.FreeHGlobal(buffer); }
    }

    public static List<uint> Find(string name)
    {
        EnumAdapters list = new EnumAdapters();
        if (D3DKMTEnumAdapters2(ref list) != 0) throw new InvalidOperationException("Adapter count failed");
        int size = Marshal.SizeOf(typeof(AdapterInfo));
        list.Adapters = Marshal.AllocHGlobal(size * (int)list.Count);
        try
        {
            if (D3DKMTEnumAdapters2(ref list) != 0) throw new InvalidOperationException("Adapter enumeration failed");
            List<uint> matches = new List<uint>();
            for (int i = 0; i < list.Count; i++)
            {
                AdapterInfo info = (AdapterInfo)Marshal.PtrToStructure(IntPtr.Add(list.Adapters, i * size), typeof(AdapterInfo));
                RegistryInfo registry = new RegistryInfo();
                if (Query(info.Handle, 8, ref registry) && registry.Adapter.IndexOf(name, StringComparison.OrdinalIgnoreCase) >= 0)
                    matches.Add(info.Handle);
            }
            return matches;
        }
        finally { Marshal.FreeHGlobal(list.Adapters); }
    }

    public static bool Read(uint handle, out PerfData data)
    {
        data = new PerfData();
        return Query(handle, 62, ref data);
    }
}
'@

$keepalive = $null
try {
    $handles = [WddmSensors]::Find($AdapterName)
    if ($handles.Count -lt 1) { throw "No WDDM adapter matches '$AdapterName'" }
    $handle = $null
    foreach ($candidate in $handles) {
        $probe = New-Object WddmSensors+PerfData
        if ([WddmSensors]::Read($candidate, [ref]$probe) -and $probe.TemperatureDeciCelsius -gt 0) { $handle = $candidate; break }
    }
    if ($null -eq $handle) { throw 'The driver reports no usable temperature for this adapter' }

    if ($KeepWslDistribution) {
        # Bounded: the client exits on its own shortly after the sampling deadline.
        $keepalive = Start-Process -FilePath 'wsl.exe' -WindowStyle Hidden -PassThru -ArgumentList @(
            '-d', $KeepWslDistribution, '-e', 'sleep', [string]($DurationSeconds + 60))
        $identity.keepalive_pid = $keepalive.Id
        Write-Identity
    }
    if ($OutputPath) { 'utc,temperature_c,fan_rpm,power_percent,memory_mhz' | Out-File -FilePath $OutputPath -Encoding ascii }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $lastStatus = 0.0
    $culture = [Globalization.CultureInfo]::InvariantCulture
    $identity.end_reason = 'duration'
    while ($clock.Elapsed.TotalSeconds -lt $DurationSeconds) {
        if ($StopFile -and (Test-Path -LiteralPath $StopFile)) { $identity.end_reason = 'stop_file'; break }
        $sample = New-Object WddmSensors+PerfData
        if (-not [WddmSensors]::Read($handle, [ref]$sample)) { throw 'Sensor query failed' }
        if ($sample.TemperatureDeciCelsius -le 0) {
            $identity.skipped_zero_readings++
        } else {
            $nowUtc = [DateTime]::UtcNow.ToString('o')
            $line = [string]::Format($culture, '{0},{1:F1},{2},{3:F1},{4:F0}',
                $nowUtc, ($sample.TemperatureDeciCelsius / 10.0), $sample.FanRpm,
                ($sample.PowerTenthsPercent / 10.0), ($sample.MemoryFrequency / 1e6))
            # One call per complete line keeps partial lines to the very end of the file.
            if ($OutputPath) { [IO.File]::AppendAllText($OutputPath, "$line`r`n", [Text.Encoding]::ASCII) } else { $line }
            $identity.samples++
            $identity.last_valid_utc = $nowUtc
        }
        if ($clock.Elapsed.TotalSeconds - $lastStatus -ge 5) {
            Write-Identity
            $lastStatus = $clock.Elapsed.TotalSeconds
        }
        Start-Sleep -Milliseconds $IntervalMilliseconds
    }
} catch {
    $identity.end_reason = "error: $($_.Exception.Message)"
    throw
} finally {
    if ($keepalive -and -not $keepalive.HasExited) { Stop-Process -Id $keepalive.Id -Force -ErrorAction SilentlyContinue }
    $identity.ended_utc = (Get-Date).ToUniversalTime().ToString('o')
    Write-Identity
}
