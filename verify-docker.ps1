# Run from Windows PowerShell after Docker Desktop starts in Linux container mode.
$ErrorActionPreference = "Stop"
$cli = Join-Path $env:LOCALAPPDATA "Programs\DockerDesktop\resources\bin\docker.exe"
if (!(Test-Path $cli)) { $cli = (Get-Command docker.exe).Source }
function Invoke-VectorlabDocker {
    & $cli --host npipe:////./pipe/dockerDesktopLinuxEngine @args
    if ($LASTEXITCODE -ne 0) { throw "Docker failed with exit code $LASTEXITCODE" }
}
function Wait-VectorlabHttp($url) {
    for ($i=0; $i -lt 45; $i++) {
        try { return Invoke-RestMethod $url -TimeoutSec 4 } catch { Start-Sleep -Seconds 2 }
    }
    throw "Service did not respond at $url"
}
Push-Location $PSScriptRoot
try {
    Invoke-VectorlabDocker version
    $tag = "vectorlab:local-" + (Get-Date -Format yyyyMMddHHmmss)
    Invoke-VectorlabDocker build -t $tag .
    Invoke-VectorlabDocker run --rm -e REAL_MODELS=1 $tag python -m pytest -q -p no:cacheprovider
    Invoke-VectorlabDocker run --rm $tag python smoke_search.py
    Invoke-VectorlabDocker run -d --name vectorlab-ui -p 127.0.0.1:8502:8501 $tag
    Invoke-VectorlabDocker run -d --name vectorlab-api -p 127.0.0.1:8001:8000 $tag python -m uvicorn api:app --host 0.0.0.0 --port 8000
    if ((Wait-VectorlabHttp "http://127.0.0.1:8502/_stcore/health") -ne "ok") { throw "UI unhealthy" }
    if ((Wait-VectorlabHttp "http://127.0.0.1:8001/evaluate").summary.Count -ne 9) { throw "API response mismatch" }
    Write-Output "Verified http://127.0.0.1:8502/ and http://127.0.0.1:8001/docs"
} finally { Pop-Location }
