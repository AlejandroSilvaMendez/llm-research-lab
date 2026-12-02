[CmdletBinding()]
param([string]$Distribution = 'Ubuntu-24.04')

function Write-Check {
    param([string]$Status, [string]$Check, [string]$Detail)
    [ordered]@{ status = $Status; check = $Check; detail = $Detail } |
        ConvertTo-Json -Compress
}

function Invoke-WslCheck {
    param([string[]]$Arguments)
    $lines = & wsl.exe @Arguments 2>&1
    $code = $LASTEXITCODE
    @{
        Code = $code
        Text = (($lines | Out-String).Replace([string][char]0, '')).Trim().Trim([char]0xFEFF)
    }
}

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    Write-Check fail wsl_cli 'wsl.exe not found'
    Write-Check not_run ubuntu 'WSL is unavailable'
    exit 1
}

$failed = $false
foreach ($argument in @('--version', '--status', '--list')) {
    $options = @($argument)
    if ($argument -eq '--list') { $options += '--verbose' }
    $result = Invoke-WslCheck -Arguments $options
    $status = if ($result.Code -eq 0) { 'pass' } else { 'fail'; $failed = $true }
    Write-Check $status ($options -join ' ') $result.Text
}
if ($failed) {
    Write-Check not_run ubuntu 'WSL version, status or distribution query failed'
    Write-Check not_run gpu_bridge 'Ubuntu was not started'
    exit 1
}
$escapedName = [regex]::Escape($Distribution)
if ($result.Text -notmatch "(?m)^[ *]*$escapedName\s+\S+\s+2[ \t]*\r?$") {
    Write-Check fail distribution_version "$Distribution is not listed as WSL 2"
    Write-Check not_run ubuntu 'The selected distribution is not running under WSL 2'
    exit 1
}
Write-Check pass distribution_version "$Distribution uses WSL 2"

$checks = [ordered]@{
    ubuntu = 'cat /etc/os-release && grep -qx ID=ubuntu /etc/os-release && uname -r'
    gpu_bridge = 'test -c /dev/dxg && test -r /usr/lib/wsl/lib/libdxcore.so'
    windows_interop = 'cmd.exe /d /c ver'
    package_manager = 'apt-get --version && apt-cache policy'
    network = 'curl -fsSI --connect-timeout 5 --max-time 15 https://archive.ubuntu.com/ubuntu/'
}
foreach ($check in $checks.Keys) {
    $result = Invoke-WslCheck -Arguments @(
        '--distribution', $Distribution, '--exec', 'timeout', '20s', 'bash', '-lc', $checks[$check]
    )
    $status = if ($result.Code -eq 0) { 'pass' } else { 'fail'; $failed = $true }
    Write-Check $status $check ("exit={0} {1}" -f $result.Code, $result.Text).Trim()
}
if ($failed) { exit 1 }
exit 0
