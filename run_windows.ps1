# Run Ingest on Windows (Python 3.13 + Tesseract + HF cache on E:)
#
# Usage (from repo root):
#   .\run_windows.ps1
#   .\run_windows.ps1 -Port 8080

param(
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Backend = Join-Path $Root "backend"

# Keep Hugging Face models on E: (~19 GB) — do not re-download to C:
$env:HF_HOME = "E:\hf-cache\huggingface"
$env:HF_HUB_CACHE = "E:\hf-cache\huggingface\hub"
$env:TRANSFORMERS_CACHE = $env:HF_HUB_CACHE
$env:SENTENCE_TRANSFORMERS_HOME = $env:HF_HOME
$env:EMBEDDING_DEVICE = if ($env:EMBEDDING_DEVICE) { $env:EMBEDDING_DEVICE } else { "cpu" }

# Tesseract OCR
$tess = "C:\Program Files\Tesseract-OCR"
if (Test-Path $tess) {
    $env:PATH = "$tess;" + $env:PATH
}

if (-not (Test-Path $env:HF_HOME)) {
    Write-Warning "HF_HOME not found at $($env:HF_HOME). Models may re-download to C:."
} else {
    Write-Host "HF_HOME = $($env:HF_HOME)"
}

Set-Location $Backend
Write-Host "Starting Ingest on http://localhost:$Port ..."
py -3.13 -m uvicorn app:app --host 0.0.0.0 --port $Port --reload
