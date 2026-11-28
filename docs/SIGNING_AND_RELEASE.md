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

## 2. Signed Windows Installer Pipeline (`Nullis-Setup-<ver>.exe`)

Windows SmartScreen and Smart App Control block unsigned `.exe` binaries (`os error 4551`). [`.github/workflows/release.yml`](../.github/workflows/release.yml) builds both `Nullis.exe` (PyInstaller pure-ONNX) and `Nullis-Setup-<ver>.exe` (Inno Setup 6), signs **both** executables cleanly, updates `SHA256SUMS.txt`, and publishes a GitHub Release on every `v*` tag push.

### Option A: SignPath.io Foundation (Recommended — Free for Public Open Source)

**One-time enrollment checklist:**
1. Make **`https://github.com/SiddhantRattu/Nullis`** **Public** under Apache-2.0 (SignPath Foundation only signs public OSI-approved repositories) and ensure CI passes cleanly on `main`.
2. Verify the **Code Signing Policy** section in [`README.md`](../README.md) is pushed to `main` (SignPath Foundation requires public attribution, team roles, and a privacy statement).
3. Apply for a free open-source signing organization at [SignPath Open Source](https://signpath.io/product/open-source).
4. Inside your approved SignPath dashboard:
   - Connect GitHub Actions as the **Trusted Build System** for `SiddhantRattu/Nullis`.
   - Create project slug **`nullis`**, signing policy slug **`release-signing`**, and artifact configuration slug **`default`**.
   - Generate an API token for automated signing submission.
5. In **`SiddhantRattu/Nullis` → Settings → Secrets and variables → Actions**, configure:
   - **Secret:** `SIGNPATH_API_TOKEN`
   - **Repository Variable:** `SIGNPATH_ORG_ID`

Once configured, `.github/workflows/release.yml` automatically signs both `Nullis.exe` and `Nullis-Setup-<ver>.exe` via `signpath/github-action-submit-signing-request@v3` on every release.

### Option B: Azure Trusted Signing (Commercial / Private Repos)
If switching to a paid/private commercial distribution, configure these GitHub Repository Secrets & Variables instead (leave `SIGNPATH_ORG_ID` unset):
* **Secrets:** `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_CLIENT_SECRET`
* **Variables:** `AZURE_SIGNING_ENDPOINT` (e.g. `https://eus.codesigning.azure.net`), `AZURE_SIGNING_ACCOUNT`, `AZURE_CERT_PROFILE`

### Cutting a Signed Release (`v0.1.0`)
```powershell
git tag v0.1.0
git push origin v0.1.0
```
You can also trigger a dry-run unsigned/signed build anytime via **Actions → Release Signed Nullis Installers → Run workflow** (`workflow_dispatch`).
