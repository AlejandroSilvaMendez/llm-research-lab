[CmdletBinding()]
param([switch]$SkipDxDiag)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$summary = [ordered]@{}
$failures = [ordered]@{}

function Add-Inventory {
    param([string]$Name, [scriptblock]$Query)
    try {
        $summary[$Name] = & $Query
    } catch {
        $failures[$Name] = $_.Exception.Message
    }
}

Add-Inventory windows {
    $os = Get-CimInstance Win32_OperatingSystem
    $registry = Get-ItemProperty 'HKLM:/SOFTWARE/Microsoft/Windows NT/CurrentVersion'
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    [ordered]@{
        caption = $os.Caption
        display_version = $registry.DisplayVersion
        build = "$($os.BuildNumber).$($registry.UBR)"
        architecture = $os.OSArchitecture
        visible_ram_kib = $os.TotalVisibleMemorySize
        free_ram_kib = $os.FreePhysicalMemory
        elevated = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    }
}
Add-Inventory processor {
    Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores,
        NumberOfLogicalProcessors, Architecture, VirtualizationFirmwareEnabled,
        SecondLevelAddressTranslationExtensions, VMMonitorModeExtensions
}
Add-Inventory hypervisor { (Get-CimInstance Win32_ComputerSystem).HypervisorPresent }
Add-Inventory memory_modules { @(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity, Speed) }
Add-Inventory video_controllers {
    Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, DriverDate
}
Add-Inventory disks { Get-CimInstance Win32_DiskDrive | Select-Object Model, Size }
Add-Inventory volumes {
    Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' |
        Select-Object DeviceID, FileSystem, Size, FreeSpace
}
Add-Inventory tools {
    $names = 'git', 'python', 'py', 'pip', 'wsl.exe', 'cmake', 'ninja', 'cl', 'gcc',
        'pkg-config', 'hipcc', 'rocminfo', 'amd-smi', 'curl.exe', 'winget'
    foreach ($name in $names) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        [ordered]@{ name = $name; status = if ($command) { 'found' } else { 'missing' }
            path = $command.Source }
    }
}
Add-Inventory versions {
    $queries = [ordered]@{
        git = @('--version')
        python = @('--version')
        wsl = @('--version')
    }
    foreach ($name in $queries.Keys) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if (-not $command) {
            [ordered]@{ name = $name; status = 'not_run' }
            continue
        }
        $arguments = $queries[$name]
        $lines = & $command.Source @arguments 2>&1
        $code = $LASTEXITCODE
        [ordered]@{
            name = $name
            status = if ($code -eq 0) { 'pass' } else { 'fail' }
            exit_code = $code
            output = (($lines | Out-String).Replace([string][char]0, '')).Trim()
        }
    }
}
Add-Inventory wsl_global_config_exists { Test-Path -LiteralPath "$env:USERPROFILE/.wslconfig" }
if ($SkipDxDiag) {
    $summary['dedicated_vram'] = @{ status = 'not_run'; reason = 'Skipped by request' }
} else {
    Add-Inventory dedicated_vram {
        $dx = Join-Path ([System.IO.Path]::GetTempPath()) ("llm-dxdiag-" + [guid]::NewGuid() + ".xml")
        try {
            $process = Start-Process -FilePath dxdiag.exe -ArgumentList @(
                '/whql:off', '/x', ('"' + $dx + '"')
            ) -WindowStyle Hidden -PassThru
            if (!$process.WaitForExit(45000)) {
                $process.Kill()
                $process.WaitForExit()
                throw 'DxDiag did not finish in 45 seconds'
            }
            [xml]$xml = Get-Content -LiteralPath $dx -Raw
            [ordered]@{
                status = 'pass'
                adapters = $xml.DxDiag.DisplayDevices.DisplayDevice |
                    Select-Object CardName, DedicatedMemory, DriverVersion, DriverModel
            }
        } finally {
            if (Test-Path -LiteralPath $dx) { Remove-Item -LiteralPath $dx }
        }
    }
}
[ordered]@{ inventory = $summary; errors = $failures } | ConvertTo-Json -Depth 7
if ($failures.Count -gt 0) { exit 1 }
exit 0
