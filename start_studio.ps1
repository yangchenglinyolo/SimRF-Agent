param(
    [ValidateSet('Browser','CLI')][string]$Mode = 'Browser',
    [int]$Port = 8765
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$studioCandidates = @(
    (Join-Path $PSScriptRoot '.venv/Scripts/python.exe'),
    'C:/Users/admin/anaconda3/python.exe',
    'C:/Users/admin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
)
$studioPython = $studioCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $studioPython) {
    $studioCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($studioCommand) { $studioPython = $studioCommand.Source }
}
if (-not $studioPython) { throw 'Python 3.10+ is required.' }
$env:PYTHONIOENCODING = 'utf-8'
if ($Mode -eq 'CLI') {
    & $studioPython -m tools.studio chat --port $Port
} else {
    & $studioPython -m tools.studio open --port $Port
}
exit $LASTEXITCODE
