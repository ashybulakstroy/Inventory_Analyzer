$envFile = Join-Path $PSScriptRoot '.env'
$port = 8040
$bindHost = '0.0.0.0'
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            $k = $Matches[1]; $v = $Matches[2].Trim()
            if ($k -eq 'PORT') { $port = [int]$v }
            if ($k -eq 'HOST') { $bindHost = $v }
        }
    }
}
Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 1
$logs = Join-Path $PSScriptRoot 'logs'
if (-not (Test-Path $logs)) { New-Item -ItemType Directory -Path $logs | Out-Null }
& "$PSScriptRoot\.venv\Scripts\python" -m uvicorn app.main:app --host $bindHost --port $port --reload --reload-delay 5 > "$logs\server.log" 2>&1
