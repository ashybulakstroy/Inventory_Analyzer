$port=8040
$existing=Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if($existing){
  $existing | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
  Start-Sleep -Seconds 1
}
.venv\Scripts\python -m uvicorn app.main:app --host 0.0.0.0 --port $port --reload --reload-delay 5 > logs\server.log 2>&1
