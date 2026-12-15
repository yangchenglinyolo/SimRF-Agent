[CmdletBinding()]
param([ValidateSet('start','stop','status')] [string] $Action = 'status')

$ErrorActionPreference = 'Stop'
$root = 'D:\rf_local_model'
$exe = Join-Path $root 'runtime-verified\llama-server.exe'
$model = Join-Path $root 'Qwen3-1.7B-Q8_0.gguf'
$stateFile = Join-Path $root 'rf-server-state.json'
$url = 'http://127.0.0.1:17843'
$alias = 'qwen3-1.7b-rf'

function Get-OwnedServer {
    if (!(Test-Path -LiteralPath $stateFile)) { return }
    $saved = Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json
    $p = Get-Process -Id $saved.pid -ErrorAction SilentlyContinue
    if ($p -and $p.Path -eq $exe -and $p.StartTime.ToUniversalTime().Ticks.ToString() -eq $saved.start_ticks) { $p }
}

$running = Get-OwnedServer
if ($Action -eq 'stop') {
    if ($running) { $running.Kill(); $running.WaitForExit(5000) | Out-Null }
    'RF inference server stopped.'
    return
}
if ($Action -eq 'status') {
    if (!$running) { 'RF inference server is not running.'; return }
    Invoke-RestMethod -Uri "$url/v1/models" -TimeoutSec 5 | ConvertTo-Json -Depth 5
    return
}
if (!$running) {
    if (Get-NetTCPConnection -State Listen -LocalPort 17843 -ErrorAction SilentlyContinue) {
        throw "Port 17843 is in use by another process."
    }
    if ((Get-FileHash -LiteralPath $model).Hash -ne '061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a') {
        throw 'Model SHA256 does not match the pinned Qwen artifact.'
    }
    if ((Get-FileHash -LiteralPath $exe).Hash -ne 'da5dfb2b58dbd84ec59438fde4f846368308c545874b6955b2f8e5e96659635a') {
        throw 'Unexpected llama-server executable.'
    }
    $argsList = @('-m',$model,'--alias',$alias,'--host','127.0.0.1','--port','17843',
        '--jinja','--reasoning','off','--reasoning-budget','0','--temp','0','--seed','42',
        '--ctx-size','16384','--parallel','1','--device','Vulkan0','--gpu-layers','all','--no-webui')
    $running = Start-Process -FilePath $exe -ArgumentList $argsList -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $root 'llama.stdout.log') -RedirectStandardError (Join-Path $root 'llama.stderr.log')
    @{pid=$running.Id; start_ticks=$running.StartTime.ToUniversalTime().Ticks.ToString(); url=$url; model=$alias} | ConvertTo-Json | Set-Content -LiteralPath $stateFile -Encoding utf8
}
for ($i=0; $i -lt 90; $i++) {
    if ($running.HasExited) { throw "llama-server exited. See $root\llama.stderr.log." }
    try {
        $health = Invoke-RestMethod -Uri "$url/health" -TimeoutSec 2
        if ($health.status -eq 'ok') { "Ready: $url/v1 ($alias)"; return }
    } catch { }
    Start-Sleep -Seconds 1
}
throw "Readiness timeout. See $root\llama.stderr.log."
