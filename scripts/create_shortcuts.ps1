$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$IconPath = Join-Path $RepoRoot "packaging\windows\nullis.ico"
$LauncherPath = Join-Path $RepoRoot "launch_app.ps1"
$PythonWPath = Join-Path $RepoRoot ".venv\Scripts\pythonw.exe"
$DesktopDir = [Environment]::GetFolderPath("Desktop")

# Remove legacy shortcuts if present
foreach ($oldPath in @(
    (Join-Path $RepoRoot "Local Hybrid RAG.lnk"),
    (Join-Path $DesktopDir "Local Hybrid RAG.lnk")
)) {
    if (Test-Path $oldPath) {
        Remove-Item -Force $oldPath
    }
}

$WshShell = New-Object -ComObject WScript.Shell
$Targets = @(
    (Join-Path $RepoRoot "Nullis.lnk"),
    (Join-Path $DesktopDir "Nullis.lnk")
)

foreach ($ShortcutPath in $Targets) {
    $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
    if (Test-Path $PythonWPath) {
        $Shortcut.TargetPath = $PythonWPath
        $Shortcut.Arguments = "-m rag_agent desktop"
    } else {
        $Shortcut.TargetPath = "powershell.exe"
        $Shortcut.Arguments = "-ExecutionPolicy Bypass -WindowStyle Hidden -File `"$LauncherPath`""
    }
    $Shortcut.WorkingDirectory = $RepoRoot
    $Shortcut.Description = "Launch Nullis Desktop App"
    if (Test-Path $IconPath) {
        $Shortcut.IconLocation = "$IconPath,0"
    }
    $Shortcut.Save()
    $bytes = (Get-Item $ShortcutPath).Length
    Write-Host "Created shortcut: $ShortcutPath ($bytes bytes)" -ForegroundColor Green
}
