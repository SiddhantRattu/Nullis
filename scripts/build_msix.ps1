param(
    [string]$Version = "0.2.5",
    [string]$PackageName = "SiddhantRattu.Nullis",
    [string]$Publisher = "CN=SiddhantRattu",
    [string]$PublisherDisplayName = "Siddhant Rattu",
    [string]$SignPfx = "",
    [string]$SignPassword = "",
    [switch]$SkipPyInstaller
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$DistDir = Join-Path $RepoRoot "dist"
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null

# Normalize 3-part SemVer (0.2.5 -> 0.2.5.0) required by MSIX AppxManifest
$cleanVer = $Version.TrimStart("v").Split("-")[0]
$parts = $cleanVer.Split(".")
while ($parts.Count -lt 4) { $parts += "0" }
$msixVer = ($parts[0..3] -join ".")

if (-not $SkipPyInstaller) {
    Write-Host "Building PyInstaller bundle for MSIX packaging..." -ForegroundColor Cyan
    & .\.venv\Scripts\python.exe -m PyInstaller --noconfirm --distpath (Join-Path $DistDir "pyinstaller") packaging\windows\nullis.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed (exit code $LASTEXITCODE). Install PyInstaller with: uv pip install --python .\.venv\Scripts\python.exe pyinstaller"
    }
}

$BundleDir = Join-Path $DistDir "pyinstaller\Nullis"
if (-not (Test-Path (Join-Path $BundleDir "Nullis.exe"))) {
    throw "PyInstaller output not found at $BundleDir\Nullis.exe"
}

$StageDir = Join-Path ([System.IO.Path]::GetTempPath()) ("nullis-msix-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

try {
    Copy-Item -Path (Join-Path $BundleDir "*") -Destination $StageDir -Recurse -Force
    Copy-Item -Path (Join-Path $RepoRoot "packaging\msix\Assets") -Destination (Join-Path $StageDir "Assets") -Recurse -Force

    # Strip OPC-invalid bracketed paths (e.g. python-docx's unused default-docx-template\[Content_Types].xml)
    $docxTplDir = Join-Path $StageDir "_internal\docx\templates\default-docx-template"
    if (Test-Path $docxTplDir) {
        Remove-Item -Path $docxTplDir -Recurse -Force
    }
    Get-ChildItem -Path $StageDir -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '[\[\]]' } |
        Remove-Item -Force

    $manifestTpl = Get-Content -Path (Join-Path $RepoRoot "packaging\msix\AppxManifest.xml") -Raw -Encoding UTF8
    $rendered = $manifestTpl.Replace("{{PACKAGE_NAME}}", $PackageName).Replace("{{PUBLISHER}}", $Publisher).Replace("{{PUBLISHER_DISPLAY_NAME}}", $PublisherDisplayName).Replace("{{VERSION}}", $msixVer)
    [System.IO.File]::WriteAllText((Join-Path $StageDir "AppxManifest.xml"), $rendered, [System.Text.UTF8Encoding]::new($false))

    $makeappx = Get-Command makeappx.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1
    if (-not $makeappx) {
        $sdkBin = Get-ChildItem -Path "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\makeappx.exe" -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -ExpandProperty FullName -First 1
        $makeappx = $sdkBin
    }
    if (-not $makeappx) {
        throw "Windows 10/11 SDK makeappx.exe not found. Install Windows SDK or run in GitHub Actions windows-latest."
    }

    $OutMsix = Join-Path $DistDir "Nullis-$cleanVer-x64.msix"
    if (Test-Path $OutMsix) { Remove-Item -Force $OutMsix }
    & $makeappx pack /d $StageDir /p $OutMsix /o
    if ($LASTEXITCODE -ne 0) { throw "makeappx pack failed with exit code $LASTEXITCODE" }

    if ($SignPfx -and (Test-Path $SignPfx)) {
        $signtool = Get-Command signtool.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1
        if (-not $signtool) {
            $signtool = Get-ChildItem -Path "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue |
                Sort-Object FullName -Descending | Select-Object -ExpandProperty FullName -First 1
        }
        if (-not $signtool) { throw "signtool.exe not found for PFX signing." }
        $signArgs = @("sign", "/fd", "SHA256", "/f", $SignPfx, "/tr", "http://timestamp.acs.microsoft.com", "/td", "SHA256")
        if ($SignPassword) { $signArgs += @("/p", $SignPassword) }
        $signArgs += $OutMsix
        & $signtool @signArgs
        if ($LASTEXITCODE -ne 0) { throw "signtool failed with exit code $LASTEXITCODE" }
    }

    Write-Host "Built MSIX package: $OutMsix" -ForegroundColor Green
}
finally {
    if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
}
