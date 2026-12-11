# Windows PowerShell: download only what a laptop without a GPU needs.
#
#   powershell -ExecutionPolicy Bypass -File scripts\download_data_local.ps1
#
# Gets Set5, Set14, BSD100, Urban100 (benchmark.tar), DIV2K validation (100
# images) and the EDSR weights. Skips the 3.5 GB DIV2K training set, which
# only the GPU machines need. Resumable: run it again if it stops.
#
# STATUS: NOT TESTED. It was written without access to a Windows machine. It
# relies on curl.exe and tar.exe, both shipped with Windows 10 (1803) and
# later. If it fails, the same files can be fetched by hand; the URLs are in
# scripts/download_data.sh.

$ErrorActionPreference = "Stop"
$UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
$root = Join-Path (Get-Location) "data"
$weights = Join-Path (Get-Location) "weights"
New-Item -ItemType Directory -Force -Path $root, $weights | Out-Null

function Get-Resumable($url, $out, $ref) {
    for ($i = 1; $i -le 40; $i++) {
        & curl.exe -L --fail -C - --connect-timeout 30 --speed-limit 20000 --speed-time 60 `
            -A $UA -e $ref -o $out $url
        if ($LASTEXITCODE -eq 0) { return }
        if ($LASTEXITCODE -eq 33) { Remove-Item -Force -ErrorAction SilentlyContinue $out }
        Write-Host "  [retry] attempt $i failed (curl exit $LASTEXITCODE); waiting 10 s"
        Start-Sleep -Seconds 10
    }
    throw "download failed: $url"
}

Set-Location $root

if (-not (Test-Path "DIV2K_valid_HR") -or (Get-ChildItem "DIV2K_valid_HR" -Filter *.png).Count -lt 100) {
    Write-Host "== DIV2K validation"
    Get-Resumable "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip" "DIV2K_valid_HR.zip" "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
    & tar.exe -xf DIV2K_valid_HR.zip
    if ($LASTEXITCODE -ne 0) { throw "could not extract DIV2K_valid_HR.zip (delete it and rerun)" }
    Remove-Item DIV2K_valid_HR.zip
}

if (-not (Test-Path "Urban100") -or (Get-ChildItem "Urban100" -Filter *.png).Count -lt 100) {
    Write-Host "== Benchmarks"
    if (-not (Test-Path "benchmark")) {
        Get-Resumable "https://cv.snu.ac.kr/research/EDSR/benchmark.tar" "benchmark.tar" "https://cv.snu.ac.kr/research/EDSR/"
        & tar.exe -xf benchmark.tar
        if ($LASTEXITCODE -ne 0) { throw "could not extract benchmark.tar (delete it and rerun)" }
    }
    foreach ($pair in @(@("Set5","Set5"), @("Set14","Set14"), @("B100","BSD100"), @("Urban100","Urban100"))) {
        $src = Join-Path "benchmark" (Join-Path $pair[0] "HR")
        New-Item -ItemType Directory -Force -Path $pair[1] | Out-Null
        Copy-Item -Path (Join-Path $src "*.png") -Destination $pair[1] -ErrorAction Stop
    }
    Remove-Item -Force benchmark.tar -ErrorAction SilentlyContinue
}

Set-Location $weights
if (-not (Test-Path "edsr_x4.pt") -or (Get-Item "edsr_x4.pt").Length -lt 100000000) {
    Write-Host "== EDSR weights"
    Get-Resumable "https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt" "edsr_x4.pt" "https://cv.snu.ac.kr/research/EDSR/"
}

Set-Location $root
Write-Host ""
foreach ($d in "DIV2K_valid_HR","Set5","Set14","BSD100","Urban100") {
    $n = 0; if (Test-Path $d) { $n = (Get-ChildItem $d -Filter *.png).Count }
    Write-Host ("  {0,-16} {1} images" -f $d, $n)
}
Write-Host "  want: 100, 5, 14, 100, 100"
