param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

Set-Location $PSScriptRoot
& ".\.venv\Scripts\python.exe" -m rag_agent desktop @ExtraArgs
