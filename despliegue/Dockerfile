# Imagen del buscador para Azure Container Apps (ver subir_azure.sh) o Hugging Face Spaces (subir_space.sh).
# Contexto: la carpeta codigo/; .dockerignore deja pasar solo src/, requirements.txt y los dos archivos de datos.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

USER user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
COPY --chown=user src/ src/
COPY --chown=user data/ data/

# Descarga el modelo y arma los índices BM25 y LSH al construir, para que el Space arranque rápido.
RUN python -c "import sys; sys.path.insert(0, 'src'); from app import Buscador; Buscador('data/procesado/corpus.jsonl.gz', 'data/procesado/embeddings.npy')"

EXPOSE 7860
CMD ["python", "src/app.py", "--corpus", "data/procesado/corpus.jsonl.gz", "--emb", "data/procesado/embeddings.npy", \
     "--host", "0.0.0.0", "--puerto", "7860", "--no-abrir"]
