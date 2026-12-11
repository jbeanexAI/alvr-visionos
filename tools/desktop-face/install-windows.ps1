# Sets up the desktop face tracker in this folder: a private Python (python\), a venv with MediaPipe (venv\), the
# face landmarker model, and firewall rules that let it receive Bonjour replies and serve its status port to the
# local subnet only. Run from an elevated PowerShell:
#   powershell -ExecutionPolicy Bypass -File install-windows.ps1 [-DesktopShortcut]
param(
    [string]$PythonVersion = "3.14.10",
    [switch]$DesktopShortcut
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$here = $PSScriptRoot
$pythonDir = Join-Path $here "python"
$venvPython = Join-Path $here "venv\Scripts\python.exe"

if (-not (Test-Path "$pythonDir\python.exe")) {
    $installer = Join-Path $env:TEMP "python-$PythonVersion-amd64.exe"
    Write-Output "Downloading Python $PythonVersion"
    Invoke-WebRequest -UseBasicParsing "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-amd64.exe" -OutFile $installer
    $signature = Get-AuthenticodeSignature $installer
    if ($signature.Status -ne "Valid" -or $signature.SignerCertificate.Subject -notmatch "Python Software Foundation") {
        throw "Python installer signature check failed: $($signature.Status) $($signature.SignerCertificate.Subject)"
    }
    $arguments = @("/quiet", "InstallAllUsers=0", "TargetDir=$pythonDir", "Include_launcher=0", "Include_test=0",
                   "Include_doc=0", "Include_tcltk=0", "Shortcuts=0", "AssociateFiles=0", "PrependPath=0")
    $process = Start-Process $installer -ArgumentList $arguments -Wait -PassThru
    if ($process.ExitCode -ne 0) { throw "Python installer exited with $($process.ExitCode)" }
    Remove-Item $installer
}

if (-not (Test-Path $venvPython)) {
    & "$pythonDir\python.exe" -m venv (Join-Path $here "venv")
}
& $venvPython -m pip install --quiet --disable-pip-version-check "mediapipe==0.10.35" "zeroconf>=0.130" "sounddevice"
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

$model = Join-Path $here "face_landmarker.task"
if (-not (Test-Path $model)) {
    Invoke-WebRequest -UseBasicParsing "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile $model
}

# The venv's python.exe and pythonw.exe are launchers that run the base interpreter, so all four need a rule.
$programs = @("$pythonDir\python.exe", "$pythonDir\pythonw.exe", $venvPython, (Join-Path $here "venv\Scripts\pythonw.exe"))
foreach ($program in $programs) {
    $name = "ALVR desktop face tracker ($program)"
    if (-not (Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -DisplayName $name -Direction Inbound -Program $program -RemoteAddress LocalSubnet `
            -Action Allow -Profile Any | Out-Null
    }
}

if ($DesktopShortcut) {
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath("Desktop")) "ALVR Desktop Face Tracking.lnk"))
    $shortcut.TargetPath = Join-Path $here "start-desktop-face.cmd"
    $shortcut.WorkingDirectory = $here
    $shortcut.Save()
}

& $venvPython -c "import mediapipe, cv2, zeroconf, sounddevice; print('mediapipe', mediapipe.__version__, '| opencv', cv2.__version__)"
Write-Output "Desktop face tracker installed in $here"
