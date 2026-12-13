#!/bin/sh
# Sube el buscador a un Space de Hugging Face (Docker). Antes: hf auth login (token con permiso de escritura).
#   sh despliegue/subir_space.sh USUARIO/NOMBRE_DEL_SPACE        (desde la carpeta codigo/)
# El Space se crea si no existe y se reconstruye solo después de cada subida.
set -e
SPACE=${1:?uso: sh despliegue/subir_space.sh USUARIO/NOMBRE_DEL_SPACE}
HF=${HF:-hf}

$HF repos create "$SPACE" --repo-type space --space-sdk docker --exist-ok
# Cada subida reconstruye el Space; el Dockerfile va al final para que la última construcción tenga todo.
$HF upload "$SPACE" data/procesado/corpus.jsonl.gz data/procesado/corpus.jsonl.gz --repo-type space
$HF upload "$SPACE" data/procesado/embeddings.npy data/procesado/embeddings.npy --repo-type space
$HF upload "$SPACE" requirements.txt requirements.txt --repo-type space
$HF upload "$SPACE" despliegue/README.md README.md --repo-type space
$HF upload "$SPACE" src src --repo-type space --include "*.py" --include "app.html" --include "img/*.jpg"
$HF upload "$SPACE" despliegue/Dockerfile Dockerfile --repo-type space
echo "listo: https://huggingface.co/spaces/$SPACE"
