param(
    [string]$Version = "0.2.6",
    [string]$PackageName = "SiddhantRattu.Nullis",
    [string]$Publisher = "CN=6CA32797-9A21-4EC8-9A77-D5F56AC30D88",
    [string]$PublisherDisplayName = "Siddhant Rattu",
    [string]$SignPfx = "",
    [string]$SignPassword = "",
    [string]$LlamaRuntimeDir = "",
    [switch]$FetchVulkanLlamaServer,
    [switch]$SkipPyInstaller
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$DistDir = Join-Path $RepoRoot "dist"
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null

# Normalize 3-part SemVer (0.2.6 -> 0.2.6.0) required by MSIX AppxManifest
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

    # Bundle Store-safe Vulkan llama-server.exe runtime if provided or requested via -FetchVulkanLlamaServer
    $TargetLlamaDir = Join-Path $StageDir "runtime\llama-server"
    $DefaultLlamaDir = Join-Path $RepoRoot "packaging\msix\runtime\llama-server"
    $EffectiveLlamaDir = if ($LlamaRuntimeDir) { $LlamaRuntimeDir } elseif (Test-Path (Join-Path $DefaultLlamaDir "llama-server.exe")) { $DefaultLlamaDir } else { "" }
    if ($EffectiveLlamaDir -and (Test-Path (Join-Path $EffectiveLlamaDir "llama-server.exe"))) {
        Write-Host "Bundling llama-server runtime from $EffectiveLlamaDir..." -ForegroundColor Cyan
        New-Item -ItemType Directory -Force -Path $TargetLlamaDir | Out-Null
        Copy-Item -Path (Join-Path $EffectiveLlamaDir "*") -Destination $TargetLlamaDir -Recurse -Force
    }
    elseif ($FetchVulkanLlamaServer) {
        Write-Host "Fetching official Windows Vulkan llama-server release for Store bundle..." -ForegroundColor Cyan
        New-Item -ItemType Directory -Force -Path $TargetLlamaDir | Out-Null
        $rels = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15" -Headers @{ "Accept" = "application/vnd.github+json"; "User-Agent" = "Nullis-Build" }
        $rel = $null
        $asset = $null
        foreach ($candidate in $rels) {
            $found = $candidate.assets | Where-Object { $_.name -like "*bin-win-vulkan-x64.zip" -or $_.name -like "*vulkan*win64*.zip" } | Select-Object -First 1
            if ($found) {
                $rel = $candidate
                $asset = $found
                break
            }
        }
        if (-not $asset) { throw "Could not find Windows Vulkan zip asset in recent llama.cpp releases." }
        $TmpZip = Join-Path $StageDir "llama-vulkan.zip"
        $TmpExtract = Join-Path $StageDir "llama-vulkan-extract"
        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $TmpZip -UseBasicParsing
        Expand-Archive -Path $TmpZip -DestinationPath $TmpExtract -Force
        Get-ChildItem -Path $TmpExtract -Recurse -File | ForEach-Object {
            Copy-Item -Path $_.FullName -Destination (Join-Path $TargetLlamaDir $_.Name) -Force
        }
        if (-not (Test-Path (Join-Path $TargetLlamaDir "llama-server.exe"))) {
            throw "Extracted Vulkan archive did not contain llama-server.exe."
        }
        $metaJson = @{
            backend = "vulkan"
            release_tag = [string]$rel.tag_name
            assets = @([string]$asset.name)
            bundled = $true
        } | ConvertTo-Json -Depth 3
        [System.IO.File]::WriteAllText((Join-Path $TargetLlamaDir "runtime_meta.json"), $metaJson, [System.Text.UTF8Encoding]::new($false))
        Remove-Item -Path $TmpZip -Force -ErrorAction SilentlyContinue
        Remove-Item -Path $TmpExtract -Recurse -Force -ErrorAction SilentlyContinue
    }

    # Validate critical staged payloads before packing
    foreach ($reqRel in @("Nullis.exe", "_internal\rag_agent\ui\index.html", "_internal\rag_agent\models_catalog.json", "Assets\StoreLogo.png")) {
        $reqFull = Join-Path $StageDir $reqRel
        if (-not (Test-Path $reqFull)) {
            throw "Required MSIX payload missing from stage directory: $reqRel"
        }
    }
    if ($EffectiveLlamaDir -or $FetchVulkanLlamaServer) {
        if (-not (Test-Path (Join-Path $TargetLlamaDir "llama-server.exe"))) {
            throw "Required bundled runtime missing from stage directory: runtime\llama-server\llama-server.exe"
        }
    }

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
