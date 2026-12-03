@echo off
title GEN-00 local
echo Iniciando GEN-00 en tu equipo (solo CPU). Deja esta ventana abierta.
echo Para cerrarlo, cierra esta ventana.
start "" /min cmd /c "timeout /t 8 /nobreak >nul & start http://localhost:8765"
wsl.exe -d Ubuntu-24.04 -- bash -lc "exec ~/src/llm-research-lab/scripts/linux/infer.sh serve --port 8765"
echo.
echo GEN-00 se ha detenido. Si aparece un error de puerto en uso, ya hay otra ventana abierta.
pause
