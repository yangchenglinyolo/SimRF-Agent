param(
    [ValidateSet('Browser','CLI')][string]$Mode = 'Browser',
    [int]$Port = 8765
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$studioCandidates = @(
    $env:RF_BACKEND_PYTHON,
    (Join-Path $PSScriptRoot '.venv/Scripts/python.exe'),
    (Join-Path $env:USERPROFILE 'aris-mcp/pyaedt-mcp-venv/python.exe')
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
$studioPython = $studioCandidates | Select-Object -First 1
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
