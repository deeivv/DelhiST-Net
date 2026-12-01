# PowerShell script to run the DelhiST-Net Frontend Demo
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Launching DelhiST-Net Live Interactive Web Dashboard  " -ForegroundColor Yellow
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

if (Get-Command node -ErrorAction SilentlyContinue) {
    Write-Host "Node.js detected. Starting server at http://localhost:8080..." -ForegroundColor Green
    Start-Process "http://localhost:8080"
    node server.js
} else {
    Write-Host "Node.js not found. Falling back to Python http.server on port 8080..." -ForegroundColor Yellow
    Set-Location -Path "frontend"
    Start-Process "http://localhost:8080"
    python -m http.server 8080
}
