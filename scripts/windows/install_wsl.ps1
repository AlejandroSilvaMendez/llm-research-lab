[CmdletBinding()]
param([switch]$WebDownload)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    [Console]::Error.WriteLine('Run this script in an elevated PowerShell 7 process.')
    exit 740
}

$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$logDirectory = New-Item -ItemType Directory -Force -Path (Join-Path $root 'artifacts/wsl-install')
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssffffZ')
$log = Join-Path $logDirectory.FullName "$stamp.log"
$wsl = Join-Path ([Environment]::SystemDirectory) 'wsl.exe'

function Write-InstallLog {
    param([string]$Message)
    Add-Content -LiteralPath $log -Encoding utf8 -Value $Message
}

function Invoke-Wsl {
    param([string[]]$Options)
    Write-InstallLog ('> wsl.exe ' + ($Options -join ' '))
    $capture = [System.Collections.Generic.List[string]]::new()
    & $wsl @Options 2>&1 | ForEach-Object {
        $line = ("$_").Replace([string][char]0, '').Trim([char]0xFEFF)
        $capture.Add($line)
        Write-InstallLog $line
    }
    $code = $LASTEXITCODE
    Write-InstallLog "wsl_exit_code=$code"
    [pscustomobject]@{ Code = $code; Output = $capture -join [Environment]::NewLine }
}

$exitCode = 1
try {
    Write-InstallLog "started_utc=$([DateTime]::UtcNow.ToString('o')) pid=$PID"
    $installed = Invoke-Wsl -Options @('--list', '--quiet')
    if ($installed.Code -eq 0 -and $installed.Output -match '(?m)^Ubuntu-24\.04\s*$') {
        Write-InstallLog 'status=already_registered'
        $exitCode = 0
    } else {
        $options = @('--install', '-d', 'Ubuntu-24.04', '--no-launch')
        if ($WebDownload) { $options += '--web-download' }
        $install = Invoke-Wsl -Options $options
        $exitCode = $install.Code
        $restartPattern = '(?i)(reboot|restart|reinici).{0,80}(required|take effect|necesari)' +
            '|not take effect until.{0,80}(reboot|restart)' +
            '|not be effective until.{0,80}(reboot|restart)'
        if ($exitCode -in 3010, 1641 -or $install.Output -match $restartPattern) {
            Write-InstallLog 'status=restart_required'
            $exitCode = 3010
        } else {
            $null = Invoke-Wsl -Options @('--version')
            $null = Invoke-Wsl -Options @('--list', '--verbose')
        }
    }
} catch {
    $exitCode = 1
    Write-InstallLog "error=$($_.Exception.Message)"
} finally {
    Write-InstallLog "installer_exit_code=$exitCode"
}
exit $exitCode
