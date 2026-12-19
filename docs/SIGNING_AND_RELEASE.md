# Nullis Code Signing & Release Guide

## 1. Windows Installer Release Pipeline (`Nullis-Setup-<ver>.exe`)

[`.github/workflows/release.yml`](../.github/workflows/release.yml) runs the offline test suite, builds `Nullis.exe` (PyInstaller pure-ONNX) and `Nullis-Setup-<ver>.exe` (Inno Setup 6), computes `SHA256SUMS.txt`, and publishes a GitHub Release on every `v*` tag push.

* **Out-of-the-box behavior (Unsigned):** Without signing credentials configured, `release.yml` skips signing cleanly and publishes the portable `.zip`, `Nullis-Setup-<ver>.exe`, and `SHA256SUMS.txt`. Note that Windows Smart App Control blocks unsigned `.exe` binaries (`os error 4551`), so source installs (`.\.venv\Scripts\python.exe -m rag_agent ...`) remain the recommended path until a code-signing certificate is configured.

### Enabling Code Signing Later (Azure Artifact Signing · `.NET 8` CI Pin)
When you are ready to ship Windows Smart App Control–trusted installers (including commercial/private builds via entity registration across US, CA, EU, UK, AU, or NZ; individuals US/CA), configure these GitHub Repository Secrets & Variables under **Settings → Secrets and variables → Actions**:

* **Secrets:** `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_CLIENT_SECRET`
* **Variables:** `AZURE_SIGNING_ENDPOINT` (e.g. `https://eus.codesigning.azure.net`), `AZURE_SIGNING_ACCOUNT`, `AZURE_CERT_PROFILE`

Once `AZURE_SIGNING_ACCOUNT` is set, `.github/workflows/release.yml` pins `.NET 8.0.x` (preventing `signtool` failures reported on newer `.NET` SDK runners) and signs both `Nullis.exe` and `Nullis-Setup-<ver>.exe` via **Azure Artifact Signing** (`azure/trusted-signing-action@v0.5.9`) before generating `SHA256SUMS.txt`.

### Microsoft Store MSIX Builds (Policy 10.2.3 Compliant)
Run [`scripts/build_msix.ps1`](../scripts/build_msix.ps1) against [`packaging/msix/AppxManifest.xml`](../packaging/msix/AppxManifest.xml) (optionally with `-FetchVulkanLlamaServer`) to bundle a Store-compliant Vulkan `llama-server` runtime inside `runtime/llama-server` while disabling in-app runtime installers.

### Linux (Ubuntu / Debian) Release Bundle
The `build-linux-ubuntu-bundle` job in [`.github/workflows/release.yml`](../.github/workflows/release.yml) runs on `ubuntu-latest`, validates shell script syntax and LF line endings, runs the full offline test suite, builds a Python wheel (`.whl`) and portable Ubuntu archive (`nullis-<ver>-linux-ubuntu.tar.gz` containing `scripts/install_linux.sh` and `launch_linux.sh`), generates `SHA256SUMS-linux.txt`, and attaches them to the GitHub Release alongside the Windows installers.

### Cutting a Release (`v0.2.6`)
```powershell
git tag v0.2.6
git push origin v0.2.6
```
You can also trigger a test build anytime via **Actions → Release Nullis Installers → Run workflow** (`workflow_dispatch`).
