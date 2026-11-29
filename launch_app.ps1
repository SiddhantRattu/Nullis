param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

Set-Location $PSScriptRoot
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"

$PythonW = Join-Path $PSScriptRoot ".venv\Scripts\pythonw.exe"
$PythonExe = if (Test-Path $PythonW) { $PythonW } else { Join-Path $PSScriptRoot ".venv\Scripts\python.exe" }
$ArgList = @("-m", "rag_agent", "desktop") + $ExtraArgs

Start-Process -FilePath $PythonExe -ArgumentList $ArgList -WorkingDirectory $PSScriptRoot -WindowStyle Hidden
