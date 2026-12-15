param(
    [string]$Message = "chore: update SimRF-Agent",
    [string]$RepoDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "dist\github_release_20261211\SimRF-Agent"),
    [switch]$SkipTests,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

# Resolve Python (prefer dedicated env over WindowsApps stub)
$pyCandidates = @(
    $env:RF_BACKEND_PYTHON,
    (Join-Path $env:USERPROFILE "aris-mcp\pyaedt-mcp-venv\python.exe"),
    (Join-Path $RepoDir ".venv\Scripts\python.exe")
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
$py = $pyCandidates | Select-Object -First 1
if (-not $py) { $py = (Get-Command python).Source }

# Resolve Git (prefer system Git, fallback to portable Git)
$gitCandidates = @(
    (Get-Command git -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    "C:\Program Files\Git\cmd\git.exe",
    (Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\native\git\cmd\git.exe")
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
$git = $gitCandidates | Select-Object -First 1
if (-not $git) { throw "Git executable not found. Run: winget install --id Git.Git -e" }

if (-not (Test-Path -LiteralPath $RepoDir)) {
    throw "SimRF-Agent repository not found at: $RepoDir"
}

Write-Host "[1/5] Cleaning Python/pytest caches in $RepoDir..."
Get-ChildItem -Path $RepoDir -Recurse -Directory -Force -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -in @("__pycache__", ".pytest_cache", ".ruff_cache") } |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "[2/5] Auto-sanitizing local paths and auditing secrets/binaries..."
@'
import json, pathlib, re, sys

root = pathlib.Path(sys.argv[1])
exts = {'.json', '.md', '.txt', '.csv', '.yml', '.yaml', '.ps1', '.py', '.mjs', '.js', '.html', '.cfg', '.toml', '.cmd', '.sh', '.svg'}
rules = [
    (re.compile(r'file:///+[Dd]:/Users/admin/Desktop/%E7%9B%B8%E6%8E%A7%E9%98%B5%E7%B3%BB%E7%BB%9F/RFDesignBench%20Evaluating%20Simulation-Grounded%20Language%20Agents%20for%20RF%20Engineering%20Design/', re.I), ''),
    (re.compile(r'[Dd]:[/\\]+Users[/\\]+admin[/\\]+Desktop[/\\]+%E7%9B%B8%E6%8E%A7%E9%98%B5%E7%B3%BB%E7%BB%9F[/\\]+RFDesignBench%20Evaluating%20Simulation-Grounded%20Language%20Agents%20for%20RF%20Engineering%20Design', re.I), '<WORKSPACE>'),
    (re.compile(r'[Dd]:[/\\]+Users[/\\]+admin[/\\]+Desktop[/\\]+\u76f8\u63a7\u9635\u7cfb\u7edf[/\\]+RFDesignBench Evaluating Simulation-Grounded Language Agents for RF Engineering Design', re.I), '<WORKSPACE>'),
    (re.compile(r'[Dd]:[/\\]+Users[/\\]+admin[/\\]+Desktop[/\\]+com[/\\]+(?:srf|test)', re.I), '<HFSS_WORK_DIR>'),
    (re.compile(r'[CcDd]:[/\\]+Users[/\\]+admin', re.I), '<USER_HOME>'),
    (re.compile(r'\u76f8\u63a7\u9635\u7cfb\u7edf[/\\]*'), '<WORKSPACE_PARENT>/'),
]

modified = 0
for p in sorted(root.rglob('*')):
    if not p.is_file() or '.git' in p.parts or p.suffix.lower() not in exts:
        continue
    orig = p.read_text(encoding='utf-8', errors='replace')
    txt = orig
    for pat, repl in rules:
        txt = pat.sub(repl, txt)
    if txt != orig:
        p.write_text(txt, encoding='utf-8')
        modified += 1
    if p.suffix.lower() == '.json':
        json.loads(txt)

secret_pat = re.compile(r'(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z_-]{35}|Bearer\s+[A-Za-z0-9._-]{20,})')
local_pat = re.compile(r'users[/\\]+admin|\u76f8\u63a7\u9635\u7cfb\u7edf', re.I)
forbidden_exts = {'.aedt', '.s1p', '.s2p', '.s3p', '.s4p', '.s5p', '.sqlite3', '.pyc', '.pyo', '.docx', '.zip'}

errors = []
for p in sorted(root.rglob('*')):
    if not p.is_file() or '.git' in p.parts:
        continue
    rel = str(p.relative_to(root)).replace('\\', '/')
    if p.suffix.lower() in forbidden_exts or p.name.startswith('.env') or 'credentials.yaml' in p.name.lower():
        errors.append(f'Forbidden file: {rel}')
    txt = p.read_text(encoding='utf-8', errors='ignore')
    if local_pat.search(txt):
        errors.append(f'Residual local path: {rel}')
    if secret_pat.search(txt):
        errors.append(f'Secret pattern hit: {rel}')

print(f'Sanitized {modified} file(s).')
if errors:
    for e in errors:
        print('AUDIT ERROR:', e)
    sys.exit(1)
print('Security & sanitization audit PASSED.')
'@ | & $py -B - $RepoDir
if ($LASTEXITCODE -ne 0) { exit 1 }

if (-not $SkipTests) {
    Write-Host "[3/5] Running offline tests (pytest + full Node DSH plugin suite)..."
    Push-Location $RepoDir
    & $py -B -m pytest -q
    $pyRc = $LASTEXITCODE
    node --test rf_agent/integrations/dsh/plugin.test.mjs
    $nodeRc = $LASTEXITCODE
    Pop-Location
    Get-ChildItem -Path $RepoDir -Recurse -Directory -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -in @("__pycache__", ".pytest_cache") } |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    if ($pyRc -ne 0 -or $nodeRc -ne 0) { exit 1 }
} else {
    Write-Host "[3/5] Skipping tests (-SkipTests set)."
}

Write-Host "[4/5] Staging and committing changes..."
Push-Location $RepoDir
& $git add -A
$status = & $git status --short
if ($status) {
    & $git commit -m $Message
    if ($LASTEXITCODE -ne 0) { Pop-Location; exit 1 }
} else {
    Write-Host "Working tree clean, nothing new to commit."
}

if ($DryRun) {
    Write-Host "[5/5] DryRun enabled; skipping git push."
    Pop-Location
    exit 0
}

Write-Host "[5/5] Pushing main branch to GitHub..."
& $git push origin main
$pushRc = $LASTEXITCODE
Pop-Location
exit $pushRc
