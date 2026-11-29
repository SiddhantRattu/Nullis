param(
    [switch]$CreateShortcut
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== Nullis — Windows Installer ===" -ForegroundColor Cyan

# 1. Verify uv and Python
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    Write-Host "ERROR: 'uv' was not found on PATH." -ForegroundColor Red
    Write-Host "Install uv with: powershell -ExecutionPolicy ByPass -c `"irm https://astral.sh/uv/install.ps1 | iex`""
    exit 1
}

$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pyCmd) {
    Write-Host "ERROR: System Python 3.12+ was not found on PATH." -ForegroundColor Red
    Write-Host "Install Python 3.14 or 3.12 via: winget install Python.Python.3.14"
    exit 1
}

Write-Host "[1/3] Installing Python dependencies into .venv using system Python..." -ForegroundColor Green
& uv sync --python-preference only-system
if ($LASTEXITCODE -ne 0) {
    Write-Host "uv sync failed." -ForegroundColor Red
    exit $LASTEXITCODE
}

# 2. Check Ollama connectivity & starter models
Write-Host "[2/3] Checking Ollama (http://127.0.0.1:11434)..." -ForegroundColor Green
try {
    $tags = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3
    $installed = @($tags.models | ForEach-Object { $_.name })
    Write-Host ("  Connected. Installed models: " + ($installed -join ", "))
    if (-not ($installed -contains "qwen3.5:4b")) {
        Write-Host "  Tip: Pull starter LLM with: ollama pull qwen3.5:4b" -ForegroundColor Yellow
    }
    if (-not ($installed -contains "nomic-embed-text:latest") -and -not ($installed -contains "nomic-embed-text")) {
        Write-Host "  Tip: Pull Ollama embedder (ollama pull nomic-embed-text) or use zero-VRAM CPU ONNX embeddings:" -ForegroundColor Yellow
        Write-Host "       .\.venv\Scripts\python.exe -m rag_agent config set embed_provider onnx" -ForegroundColor DarkGray
    }
    Write-Host "  Optional next-gen OCR models: ollama pull ibm/granite-docling:258m ; ollama pull glm-ocr" -ForegroundColor DarkGray
} catch {
    Write-Host "  Ollama is not running or not installed yet." -ForegroundColor Yellow
    Write-Host "  Download Ollama from https://ollama.com/download/windows, start it, then pull:"
    Write-Host "    ollama pull qwen3.5:4b"
    Write-Host "    ollama pull nomic-embed-text   # (optional if using embed_provider=onnx on CPU)"
    Write-Host "    ollama pull ibm/granite-docling:258m   # (optional layout/table OCR)"
    Write-Host "    ollama pull glm-ocr                    # (optional invoice/form OCR)"
}

# 3. Optional Desktop Shortcut
if ($CreateShortcut) {
    Write-Host "[3/3] Creating Desktop shortcut..." -ForegroundColor Green
    $Desktop = [Environment]::GetFolderPath("Desktop")
    $ShortcutPath = Join-Path $Desktop "Nullis.lnk"
    $WshShell = New-Object -ComObject WScript.Shell
    $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
    $PythonW = Join-Path $RepoRoot ".venv\Scripts\pythonw.exe"
    if (Test-Path $PythonW) {
        $Shortcut.TargetPath = $PythonW
        $Shortcut.Arguments = "-m rag_agent desktop"
    } else {
        $Shortcut.TargetPath = "powershell.exe"
        $Shortcut.Arguments = "-ExecutionPolicy Bypass -WindowStyle Hidden -File `"$RepoRoot\launch_app.ps1`""
    }
    $Shortcut.WorkingDirectory = $RepoRoot
    $Shortcut.Description = "Launch Nullis Desktop App"
    $IconPath = Join-Path $RepoRoot "packaging\windows\nullis.ico"
    if (Test-Path $IconPath) {
        $Shortcut.IconLocation = "$IconPath,0"
    }
    $Shortcut.Save()
    Write-Host "  Created shortcut: $ShortcutPath" -ForegroundColor Cyan
} else {
    Write-Host "[3/3] Setup complete! (Pass -CreateShortcut to add a Desktop shortcut.)" -ForegroundColor Green
}

Write-Host "`nLaunch anytime with:`n  .\launch_app.ps1`n" -ForegroundColor Cyan
