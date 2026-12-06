# Start (or restart) the controller drift monitor, hidden, in the logged-in desktop session, from this folder.
# Uses the Python in -Venv, by default the desktop face tracker's venv next to this folder (..\desktop-face\venv, set up
# by install-windows.ps1 with firewall rules that let it receive Bonjour replies and serve the status port to the local
# subnet). openvr, numpy and zeroconf are installed into it if missing. -MonitorArgs passes options on, e.g.
#   powershell -ExecutionPolicy Bypass -File start-drift-monitor.ps1 -MonitorArgs "--autocorrect"
param(
    [string]$Venv = (Join-Path $PSScriptRoot "..\desktop-face\venv"),
    [string]$MonitorArgs = ""
)

$ErrorActionPreference = "Stop"
$dir = $PSScriptRoot
$python = Join-Path $Venv "Scripts\python.exe"
$pythonw = Join-Path $Venv "Scripts\pythonw.exe"
if (-not (Test-Path $pythonw)) { throw "No Python venv at $Venv; pass -Venv <folder of a venv>" }

Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
    Where-Object { $_.CommandLine -like "*drift_monitor.py*" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

& $python -c "import openvr, numpy, zeroconf" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $python -m pip install --disable-pip-version-check -q openvr==2.12.1401 numpy "zeroconf>=0.130"
    if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
}

# Not elevated: an elevated OpenVR client can't join a normal SteamVR's shared IPC namespace (error 310). A temporary
# scheduled task puts it in the interactive desktop session, also when this script runs over SSH.
$name = "ALVR-Drift-Monitor-" + [guid]::NewGuid().ToString("N").Substring(0, 8)
$action = New-ScheduledTaskAction -Execute $pythonw -Argument "`"$dir\drift_monitor.py`" $MonitorArgs" -WorkingDirectory $dir
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
    -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName $name -Action $action -Principal $principal -Settings $settings | Out-Null
Start-ScheduledTask -TaskName $name
Start-Sleep -Seconds 1
Unregister-ScheduledTask -TaskName $name -Confirm:$false
Write-Output "Drift monitor started; log: $dir\drift_monitor.log, status: http://localhost:9964/status"
