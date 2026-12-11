# Windows convenience entry point; forwards all arguments to the offline CLI.
$bundled = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
if (Test-Path -LiteralPath $bundled) {
    & $bundled -X utf8 "$PSScriptRoot\rag.py" @args
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 -X utf8 "$PSScriptRoot\rag.py" @args
} else {
    & python -X utf8 "$PSScriptRoot\rag.py" @args
}
exit $LASTEXITCODE
