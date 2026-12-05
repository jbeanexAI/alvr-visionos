# Screenshot agent for face-tracking capture sessions. Must run inside the logged-in desktop session (for example
# from a scheduled task with an interactive logon). Serves http://+:9961/ to the LAN; every request needs
# ?token=<contents of agent-token.txt next to this script>. Allow TCP 9961 from the local subnet in the firewall.
#   /ping                  -> ok
#   /windows               -> visible top-level window titles
#   /shot?window=VRChat&scale=0.5&fmt=jpg&q=85
#                          -> screenshot of the first window whose title contains `window`, or of all monitors
#   /quit                  -> stop the agent
# Exits by itself after $IdleMinutes without requests.
param(
    [int]$Port = 9961,
    [int]$IdleMinutes = 30
)

$ErrorActionPreference = "Stop"
$token = (Get-Content (Join-Path $PSScriptRoot "agent-token.txt") -Raw).Trim()
$logFile = Join-Path $PSScriptRoot "face-shot-agent.log"

Add-Type -AssemblyName System.Drawing, System.Windows.Forms
Add-Type -TypeDefinition @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

public static class FaceShotNative {
    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left, Top, Right, Bottom; }

    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc cb, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hWnd);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr hWnd, StringBuilder text, int max);
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT rect);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hWnd, IntPtr hdc, uint flags);

    public static List<KeyValuePair<IntPtr, string>> VisibleWindows() {
        var result = new List<KeyValuePair<IntPtr, string>>();
        EnumWindows((h, l) => {
            if (!IsWindowVisible(h) || IsIconic(h)) return true;
            var sb = new StringBuilder(512);
            GetWindowText(h, sb, sb.Capacity);
            if (sb.Length > 0) result.Add(new KeyValuePair<IntPtr, string>(h, sb.ToString()));
            return true;
        }, IntPtr.Zero);
        return result;
    }
}
"@
[FaceShotNative]::SetProcessDPIAware() | Out-Null

function Write-Log([string]$message) {
    Add-Content -Path $logFile -Value ("{0:yyyy-MM-dd HH:mm:ss.fff} {1}" -f (Get-Date), $message)
}

function Capture-Bitmap([string]$windowFilter) {
    if ($windowFilter) {
        $match = [FaceShotNative]::VisibleWindows() | Where-Object { $_.Value -like "*$windowFilter*" } | Select-Object -First 1
        if ($match) {
            $rect = New-Object FaceShotNative+RECT
            [FaceShotNative]::GetWindowRect($match.Key, [ref]$rect) | Out-Null
            $width = $rect.Right - $rect.Left
            $height = $rect.Bottom - $rect.Top
            if ($width -gt 0 -and $height -gt 0) {
                $bitmap = New-Object System.Drawing.Bitmap $width, $height
                $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
                $hdc = $graphics.GetHdc()
                # PW_RENDERFULLCONTENT (2) captures DirectX windows even when they are covered.
                $ok = [FaceShotNative]::PrintWindow($match.Key, $hdc, 2)
                $graphics.ReleaseHdc($hdc)
                if (-not $ok) {
                    $graphics.CopyFromScreen($rect.Left, $rect.Top, 0, 0, $bitmap.Size)
                }
                $graphics.Dispose()
                return @{ Bitmap = $bitmap; Source = $match.Value }
            }
        }
    }
    $bounds = [System.Windows.Forms.SystemInformation]::VirtualScreen
    $bitmap = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $graphics.CopyFromScreen($bounds.Left, $bounds.Top, 0, 0, $bitmap.Size)
    $graphics.Dispose()
    return @{ Bitmap = $bitmap; Source = "all monitors" }
}

function Encode-Bitmap($bitmap, [double]$scale, [string]$format, [int]$quality) {
    if ($scale -gt 0 -and $scale -lt 1) {
        $scaled = New-Object System.Drawing.Bitmap ([int]($bitmap.Width * $scale)), ([int]($bitmap.Height * $scale))
        $graphics = [System.Drawing.Graphics]::FromImage($scaled)
        $graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $graphics.DrawImage($bitmap, 0, 0, $scaled.Width, $scaled.Height)
        $graphics.Dispose()
        $bitmap.Dispose()
        $bitmap = $scaled
    }
    $stream = New-Object System.IO.MemoryStream
    if ($format -eq "png") {
        $bitmap.Save($stream, [System.Drawing.Imaging.ImageFormat]::Png)
    } else {
        $codec = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object { $_.MimeType -eq "image/jpeg" }
        $parameters = New-Object System.Drawing.Imaging.EncoderParameters 1
        $parameters.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter ([System.Drawing.Imaging.Encoder]::Quality), ([long]$quality)
        $bitmap.Save($stream, $codec, $parameters)
    }
    $bitmap.Dispose()
    return $stream.ToArray()
}

function Send-Response($context, [int]$status, [string]$contentType, [byte[]]$body, [hashtable]$headers = @{}) {
    $response = $context.Response
    $response.StatusCode = $status
    $response.ContentType = $contentType
    foreach ($name in $headers.Keys) { $response.Headers[$name] = $headers[$name] }
    $response.ContentLength64 = $body.Length
    $response.OutputStream.Write($body, 0, $body.Length)
    $response.OutputStream.Close()
}

function Send-Text($context, [int]$status, [string]$text) {
    Send-Response $context $status "text/plain; charset=utf-8" ([System.Text.Encoding]::UTF8.GetBytes($text))
}

$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add("http://+:$Port/")
$listener.Start()
Write-Log "listening on port $Port"
$lastRequest = Get-Date

try {
    while ($listener.IsListening) {
        $pending = $listener.BeginGetContext($null, $null)
        while (-not $pending.AsyncWaitHandle.WaitOne(1000)) {
            if (((Get-Date) - $lastRequest).TotalMinutes -ge $IdleMinutes) {
                Write-Log "idle timeout"
                return
            }
        }
        $context = $listener.EndGetContext($pending)
        $lastRequest = Get-Date
        $query = $context.Request.QueryString
        $path = $context.Request.Url.AbsolutePath
        try {
            if ($query["token"] -ne $token) {
                Send-Text $context 403 "forbidden`n"
                continue
            }
            switch ($path) {
                "/ping" { Send-Text $context 200 "ok`n" }
                "/windows" {
                    $titles = [FaceShotNative]::VisibleWindows() | ForEach-Object { $_.Value }
                    Send-Text $context 200 (($titles -join "`n") + "`n")
                }
                "/shot" {
                    $scale = if ($query["scale"]) { [double]$query["scale"] } else { 1.0 }
                    $format = if ($query["fmt"] -eq "png") { "png" } else { "jpg" }
                    $quality = if ($query["q"]) { [int]$query["q"] } else { 85 }
                    $taken = Get-Date
                    $capture = Capture-Bitmap $query["window"]
                    $bytes = Encode-Bitmap $capture.Bitmap $scale $format $quality
                    $unix = ([DateTimeOffset]$taken).ToUnixTimeMilliseconds() / 1000.0
                    $contentType = if ($format -eq "png") { "image/png" } else { "image/jpeg" }
                    Send-Response $context 200 $contentType $bytes @{ "X-Shot-Unix-Time" = "$unix"; "X-Shot-Source" = $capture.Source }
                }
                "/quit" {
                    Send-Text $context 200 "bye`n"
                    Write-Log "quit requested"
                    return
                }
                default { Send-Text $context 404 "not found`n" }
            }
        } catch {
            Write-Log "request failed: $_"
            try { Send-Text $context 500 "error: $_`n" } catch {}
        }
    }
} finally {
    $listener.Stop()
    $listener.Close()
    Write-Log "stopped"
}
