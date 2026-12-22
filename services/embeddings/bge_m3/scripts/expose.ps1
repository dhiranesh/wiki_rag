param(
    [int]$Port = 8003,
    [string]$BindHost = "0.0.0.0"
)

$ErrorActionPreference = "Stop"
$EndpointDir = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $EndpointDir "../../..")

Write-Host "Starting BGE-M3 GGUF Embedding API on http://${BindHost}:${Port} ..."
$uvicorn = Start-Process -FilePath "python" `
    -ArgumentList "-B", "-m", "uvicorn", "services.embeddings.bge_m3.src.app:app", "--host", $BindHost, "--port", "$Port" `
    -PassThru -NoNewWindow

try {
    Start-Sleep -Seconds 3
    $cf = Get-Command cloudflared -ErrorAction SilentlyContinue
    $cfExe = if ($cf) { $cf.Source } elseif (Test-Path "C:\Program Files (x86)\cloudflared\cloudflared.exe") { "C:\Program Files (x86)\cloudflared\cloudflared.exe" } elseif (Test-Path "C:\Program Files\cloudflared\cloudflared.exe") { "C:\Program Files\cloudflared\cloudflared.exe" } else { $null }

    if ($cfExe) {
        Write-Host "Opening Cloudflare Quick Tunnel -> http://127.0.0.1:${Port} ..."
        & $cfExe tunnel --url "http://127.0.0.1:${Port}"
    }
    else {
        Write-Host "cloudflared not found; opening fallback OpenSSH tunnel via serveo.net..."
        ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R "80:127.0.0.1:${Port}" serveo.net
    }
}
finally {
    if ($uvicorn -and -not $uvicorn.HasExited) {
        Stop-Process -Id $uvicorn.Id -Force
    }
}
