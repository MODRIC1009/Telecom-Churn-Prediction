@echo off
cd /d "%~dp0"
echo GulfSignal runs locally. Leave this window open while using the dashboard.
echo Open http://127.0.0.1:4183 in your browser.
node scripts\serve.cjs
if errorlevel 1 pause
