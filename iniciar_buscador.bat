@echo off
rem Enciende el buscador en este PC y lo publica en https://minero-forestal.pages.dev
rem Doble clic para encender; cerrar las dos ventanas (o Ctrl+C) para apagar.
cd /d "%~dp0"

start "buscador (app.py)" .venv\Scripts\python src\app.py --corpus data\procesado\corpus.jsonl.gz --emb data\procesado\embeddings.npy --no-abrir

echo Cargando el buscador (puede tardar un par de minutos)...
:esperar
timeout /t 5 /nobreak >nul
curl -s -o nul http://127.0.0.1:8000/ || goto esperar

echo Buscador listo. Abriendo el tunel...
"C:\Program Files\Git\bin\bash.exe" despliegue/cloudflare/compartir.sh
pause
