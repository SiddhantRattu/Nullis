param(
    [string]$Version = "0.2.2",
    [switch]$BundleExe
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$DistDir = Join-Path $RepoRoot "dist"
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null

$ArchiveName = "nullis-v$Version-windows.zip"
$ArchivePath = Join-Path $DistDir $ArchiveName
$StagingRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("nullis-stage-" + [Guid]::NewGuid().ToString("N"))
$StageDir = Join-Path $StagingRoot "nullis-v$Version"
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

try {
    $IncludeItems = @(
        "src",
        "docs",
        "packaging",
        "scripts",
        "tests",
        "launch_app.ps1",
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "LICENSE",
        "NOTICE",
        "CHANGELOG.md",
        "CONTRIBUTING.md"
    )

    foreach ($item in $IncludeItems) {
        $srcPath = Join-Path $RepoRoot $item
        if (Test-Path $srcPath) {
            Copy-Item -Path $srcPath -Destination (Join-Path $StageDir $item) -Recurse -Force
        }
    }

    # Include eval question sets, excluding generated results_*.json
    $EvalStage = Join-Path $StageDir "eval"
    New-Item -ItemType Directory -Force -Path $EvalStage | Out-Null
    Get-ChildItem -Path (Join-Path $RepoRoot "eval") -Filter "*.json" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notlike "results_*" } |
        ForEach-Object { Copy-Item -Path $_.FullName -Destination (Join-Path $EvalStage $_.Name) -Force }

    # Strip any __pycache__ or *.pyc inside staged directories
    Get-ChildItem -Path $StageDir -Directory -Recurse -Filter "__pycache__" -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force
    Get-ChildItem -Path $StageDir -File -Recurse -Include "*.pyc", "*.pyo" -ErrorAction SilentlyContinue |
        Remove-Item -Force

    if (Test-Path $ArchivePath) {
        Remove-Item -Force $ArchivePath
    }
    $ProgressPreference = "SilentlyContinue"
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory($StagingRoot, $ArchivePath)

    $sizeMB = [Math]::Round((Get-Item $ArchivePath).Length / 1MB, 2)
    Write-Host "Created release archive: $ArchivePath ($sizeMB MB)" -ForegroundColor Green
}
finally {
    if (Test-Path $StagingRoot) {
        Remove-Item -Recurse -Force $StagingRoot
    }
}

if ($BundleExe) {
    Write-Host "Building standalone PyInstaller bundle (dist/pyinstaller)..." -ForegroundColor Cyan
    Write-Host "Note: Unsigned .exe builds require Windows code signing (Azure Trusted Signing or an Authenticode certificate) for Smart App Control." -ForegroundColor Yellow
    & .\.venv\Scripts\python.exe -m PyInstaller `
        --noconfirm `
        --distpath (Join-Path $DistDir "pyinstaller") `
        packaging\windows\nullis.spec

    $isccCmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($isccCmd) {
        Write-Host "Compiling Inno Setup installer (packaging/windows/nullis.iss)..." -ForegroundColor Cyan
        & $isccCmd.Source "/DMyAppVersion=$Version" "packaging\windows\nullis.iss"
    }
}

$checksumLines = Get-ChildItem -Path $DistDir -File |
    Where-Object { $_.Extension -in @(".zip", ".exe", ".msi") } |
    Sort-Object Name |
    ForEach-Object {
        $h = (Get-FileHash -Path $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$h  $($_.Name)"
    }
$checksumPath = Join-Path $DistDir "SHA256SUMS.txt"
[System.IO.File]::WriteAllLines($checksumPath, $checksumLines, [System.Text.UTF8Encoding]::new($false))
Write-Host "Wrote SHA-256 checksums: $checksumPath" -ForegroundColor Green
