# Microsoft Store MSIX Submission, WinGet & Windows Code Signing Guide

This guide explains how to distribute **Nullis Community** through the Microsoft Store (zero signing fee, passing Windows Smart App Control / eliminating `Error 4551`) and how to set up **Azure Artifact Signing** for **Nullis Pro**.

---

## 1. Microsoft Store MSIX (Community Edition — $0 Signing)

When packaged inside an MSIX container:
- Nullis automatically detects the packaged environment in `rag_agent.config.is_packaged_windows_app()` and stores all SQLite databases (`store.db`, `chats.db`, `memory.db`, `audit.db`) and logs under `%LOCALAPPDATA%\Nullis` (never in the read-only `WindowsApps` install folder).
- Explorer right-click `"Add to Nullis"` and the `nullis.exe` execution alias are declared declaratively in [`packaging/msix/AppxManifest.xml`](../packaging/msix/AppxManifest.xml).
- Microsoft's Store certification signs the `.msix` bundle automatically, so **Smart App Control** and **SmartScreen** trust it immediately on Windows 11.

### Build Locally (Requires Windows 10/11 SDK)
1. Reserve your app name (`Nullis`) in **Partner Center -> Apps and games -> New app -> MSIX or PWA**.
2. Open **Product Management -> Product Identity** and copy your exact:
   - `Package/Identity/Name` (e.g. `12345SiddhantRattu.Nullis`)
   - `Package/Identity/Publisher` (e.g. `CN=XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX`)
   - `Package/Properties/PublisherDisplayName`
3. Build the unsigned `.msix` for Partner Center upload (Store replaces the signature during certification):
   ```powershell
   .\scripts\build_msix.ps1 `
     -Version "0.2.5" `
     -PackageName "YOUR_STORE_PACKAGE_NAME" `
     -Publisher "CN=YOUR_STORE_PUBLISHER_GUID" `
     -PublisherDisplayName "Siddhant Rattu"
   ```
4. Test locally before uploading by signing once with a temporary test PFX or launching `dist\pyinstaller\Nullis\Nullis.exe`.
5. Upload `dist\Nullis-0.2.5-x64.msix` to Partner Center and submit for certification.

### Automated MSIX in GitHub Actions
Set these repository **Variables** in GitHub (`Settings -> Secrets and variables -> Actions -> Variables`):
- `MSIX_PACKAGE_NAME`
- `MSIX_PUBLISHER`
- `MSIX_PUBLISHER_DISPLAY_NAME`

Whenever `MSIX_PUBLISHER` is non-empty, `.github/workflows/release.yml` automatically builds and attaches `Nullis-<version>-x64.msix` alongside `SHA256SUMS.txt`.

---

## 2. Publishing to WinGet (`microsoft/winget-pkgs`)

Once a GitHub Release (`v0.2.5`+) is published with `Nullis-Setup-0.2.5.exe`:
1. Copy the SHA-256 hash of `Nullis-Setup-0.2.5.exe` from `dist\SHA256SUMS.txt`.
2. Replace `0000...` in [`packaging/winget/SiddhantRattu.Nullis.installer.yaml`](../packaging/winget/SiddhantRattu.Nullis.installer.yaml) with that uppercase SHA-256 hash.
3. Submit via `wingetcreate submit --pr https://github.com/SiddhantRattu/Nullis/releases/download/v0.2.5/Nullis-Setup-0.2.5.exe` (or open a PR to `microsoft/winget-pkgs/manifests/s/SiddhantRattu/Nullis/0.2.5/`).

---

## 3. Azure Artifact Signing (`Nullis-Pro` Outside the Store)

For direct downloads of `Nullis-Pro-Setup-*.exe` outside the Microsoft Store:
1. Enroll your organization in **Azure Artifact Signing** (Basic tier, $9.99/mo; allow 7+ business days for identity vetting).
2. Create a Certificate Profile and grant **Artifact Signing Certificate Profile Signer** RBAC to your CI Service Principal.
3. Add GitHub Secrets (`AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`) and Variables (`AZURE_SIGNING_ENDPOINT`, `AZURE_SIGNING_ACCOUNT`, `AZURE_CERT_PROFILE`).
4. `.github/workflows/release.yml` pins `.NET 8` (`actions/setup-dotnet@v4`) as required by `azure/trusted-signing-action@v0.5.9` and signs both `Nullis.exe` and `Nullis-Setup-*.exe` with RFC 3161 timestamps.
