# Nullis — Tauri v2 Native Desktop Wrapper (Sidecar Architecture)

This folder provides a lightweight **Tauri v2** native shell that spawns the **Nullis** FastAPI backend (`127.0.0.1:8420`) as a managed sidecar process and loads the UI in an Edge WebView2 window with native updater support.

## Prerequisites
- [Rustup / Cargo](https://rustup.rs/) (MSVC toolchain on Windows)
- Node.js 20+ and `@tauri-apps/cli` (`npm install -g @tauri-apps/cli@^2`)
- Standalone backend binary built via PyInstaller:
  ```powershell
  .\.venv\Scripts\python.exe -m PyInstaller packaging\windows\nullis.spec --distpath dist\pyinstaller
  ```

## Build Installer (`.msi` / `.exe`)
1. Copy `dist\pyinstaller\Nullis\Nullis.exe` to `packaging\tauri\src-tauri\binaries\nullis-server-x86_64-pc-windows-msvc.exe` (or configure `rag_agent` on PATH for development).
2. Inside `packaging\tauri`:
   ```powershell
   cargo tauri build
   ```
3. Distribute signed installers via GitHub Releases with `SHA256SUMS.txt` (generated automatically by `scripts/build_release.ps1` and `.github/workflows/release.yml`).
