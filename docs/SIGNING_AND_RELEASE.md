# Nullis Code Signing, Ed25519 Licensing & Release Guide

## 1. Asymmetric Ed25519 License Key Architecture (`NULLIS2.*`)

Nullis ships **only the 32-byte Ed25519 public key** inside the client application (`src/rag_agent/enterprise.py`). No signing secret exists in shipped binaries or source code, preventing offline key forgery.

### Generating Your Vendor Signing Keypair
Run once on your secure build/billing machine (never commit the private key):

```powershell
.\.venv\Scripts\python.exe -m rag_agent license keygen --out-dir .\private_keys
```

* Embed the generated **public key** (`DEFAULT_PUBLIC_KEY_B64` in `src/rag_agent/enterprise.py`, or inject via `RAG_LICENSE_PUBLIC_KEY`).
* Store the **private key** only on your billing/fulfillment server (e.g. Stripe/LemonSqueezy webhook) in `NULLIS_LICENSE_PRIVATE_KEY`.

### Issuing Customer License Keys
```powershell
$env:NULLIS_LICENSE_PRIVATE_KEY = "<your-base64-private-key>"
.\.venv\Scripts\python.exe -m rag_agent license issue --org "Acme Corp" --tier pro --seats 5 --expires 2027-12-31
```

---

## 2. Windows Installer Release Pipeline (`Nullis-Setup-<ver>.exe`)

[`.github/workflows/release.yml`](../.github/workflows/release.yml) runs the offline test suite, builds `Nullis.exe` (PyInstaller pure-ONNX) and `Nullis-Setup-<ver>.exe` (Inno Setup 6), computes `SHA256SUMS.txt`, and publishes a GitHub Release on every `v*` tag push.

* **Out-of-the-box behavior (Unsigned):** Without signing credentials configured, `release.yml` skips signing cleanly and publishes the portable `.zip`, `Nullis-Setup-<ver>.exe`, and `SHA256SUMS.txt`. Note that Windows Smart App Control blocks unsigned `.exe` binaries (`os error 4551`), so source installs (`.\.venv\Scripts\python.exe -m rag_agent ...`) remain the recommended path until a code-signing certificate is configured.

### Enabling Code Signing Later (Azure Artifact Signing · `.NET 8` CI Pin)
When you are ready to ship Windows Smart App Control–trusted installers (including commercial/private builds via entity registration across US, CA, EU, UK, AU, or NZ; individuals US/CA), configure these GitHub Repository Secrets & Variables under **Settings → Secrets and variables → Actions**:

* **Secrets:** `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_CLIENT_SECRET`
* **Variables:** `AZURE_SIGNING_ENDPOINT` (e.g. `https://eus.codesigning.azure.net`), `AZURE_SIGNING_ACCOUNT`, `AZURE_CERT_PROFILE`

Once `AZURE_SIGNING_ACCOUNT` is set, `.github/workflows/release.yml` pins `.NET 8.0.x` (preventing `signtool` failures reported on newer `.NET` SDK runners) and signs both `Nullis.exe` and `Nullis-Setup-<ver>.exe` via **Azure Artifact Signing** (`azure/trusted-signing-action@v0.5.9`) before generating `SHA256SUMS.txt`.

### Microsoft Store MSIX Builds (Policy 10.2.3 Compliant)
Run [`scripts/build_msix.ps1`](../scripts/build_msix.ps1) against [`packaging/msix/AppxManifest.xml`](../packaging/msix/AppxManifest.xml) (optionally with `-FetchVulkanLlamaServer`) to bundle a Store-compliant Vulkan `llama-server` runtime inside `runtime/llama-server` while disabling in-app runtime installers.

### Cutting a Release (`v0.2.2`)
```powershell
git tag v0.2.2
git push origin v0.2.2
```
You can also trigger a test build anytime via **Actions → Release Nullis Installers → Run workflow** (`workflow_dispatch`).
