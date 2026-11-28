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

## 2. Signed Windows Installer Pipeline (`Nullis-Setup.exe` & Tauri `.msi`)

Windows SmartScreen and Smart App Control block unsigned `.exe` binaries (`os error 4551`). [`.github/workflows/release.yml`](../.github/workflows/release.yml) automates building and signing both Inno Setup and Tauri v2 installers on any `v*` tag push.

### Option A: Azure Trusted Signing (Commercial — Recommended for Companies/ISVs)
Set these GitHub Repository Secrets & Variables:
* **Secrets:** `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_CLIENT_SECRET`
* **Variables:** `AZURE_SIGNING_ENDPOINT` (e.g. `https://eus.codesigning.azure.net`), `AZURE_SIGNING_ACCOUNT`, `AZURE_CERT_PROFILE`

### Option B: SignPath.io (Free for Open-Source Projects)
1. Enroll your public GitHub repo at SignPath.io (`project-slug: nullis`, `signing-policy-slug: release-signing`).
2. Add GitHub Secret `SIGNPATH_API_TOKEN` and Variable `SIGNPATH_ORG_ID`.

### Cutting a Release
```powershell
git tag v0.1.0
git push origin v0.1.0
```
GitHub Actions runs the offline test suite, builds `Nullis.exe` (PyInstaller pure-ONNX), compiles `Nullis-Setup-0.1.0.exe` (Inno Setup 6) + Tauri v2 `.msi`/`.exe`, signs artifacts when credentials are present, generates `SHA256SUMS.txt`, and publishes the GitHub Release.
