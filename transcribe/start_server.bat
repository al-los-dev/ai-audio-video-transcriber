
@echo off
chcp 65001 >nul
title Транскрибатор — сервер
color 0A
cd /d "%~dp0"

echo.
echo  ╔══════════════════════════════════════════╗
echo  ║      ТРАНСКРИБАТОР — запуск сервера      ║
echo  ╚══════════════════════════════════════════╝
echo.
echo  Не закрывайте это окно пока работаете!
echo  Люди заходят через браузер по ссылке:
echo.

:: Узнаём IP автоматически
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /i "IPv4"') do (
    set IP=%%a
    goto :found
)
:found
set IP=%IP: =%
echo  http://%IP%:7860
echo.
echo  ════════════════════════════════════════════
echo.

:: Запускаем Python из виртуального окружения
".\venv\Scripts\python.exe" app.py

echo.
echo  Сервер остановлен.
pause
