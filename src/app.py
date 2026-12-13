"""Buscador con interfaz web: lo mismo que buscar.py, en el navegador.

    python src/app.py --emb prueba/embeddings.npy                      # muestra (2000 resúmenes)
    python src/app.py --corpus data/procesado/corpus.jsonl.gz --emb data/procesado/embeddings.npy

Carga el corpus, los embeddings, el modelo y los índices (SimHash, BM25, claves LSH) una sola
vez y abre http://127.0.0.1:8000. Cada consulta tarda décimas de segundo. Sólo usa la biblioteca
estándar de Python (http.server). Por defecto escucha únicamente en esta máquina; con --host 0.0.0.0
queda abierto a la red (así corre dentro de un contenedor, ver despliegue/Dockerfile).
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

from buscar import MODELO, casi_duplicados, claves_lsh_corpus, embeddings
from hibrido import BM25, recuperar
from simhash import FirmasHamming


class Buscador:
    def __init__(self, corpus: str, emb: str | None):
        t0 = time.perf_counter()
        with gzip.open(corpus, "rt", encoding="utf-8") as f:
            self.docs = [json.loads(x) for x in f]
        self.textos = [d["texto"] for d in self.docs]
        self.corpus = corpus
        from sentence_transformers import SentenceTransformer
        self.modelo = SentenceTransformer(MODELO, device="cpu")
        if emb:
            self.X = np.load(emb).astype(np.float32)
            if len(self.X) != len(self.docs):
                raise SystemExit(f"{emb} tiene {len(self.X)} vectores y {corpus} {len(self.docs)} documentos")
        else:
            print(f"calculando los embeddings de {len(self.docs)} documentos (usar --emb para no repetirlo)...")
            self.X = embeddings(self.textos)
        self.indice = FirmasHamming(self.X.shape[1], 256).indexar(self.X)
        self.bm25 = BM25.de_corpus(self.textos, corpus)
        self.K = claves_lsh_corpus(self.textos, corpus)
        print(f"listo: {len(self.docs)} documentos cargados en {time.perf_counter() - t0:.0f} s")

    def doc(self, j: int, valor: float) -> dict:
        d = self.docs[j]
        titulo = d.get("titulo") or "(sin título)"
        if re.search(r"%[0-9A-Fa-f]{2}", titulo):  # un título de OpenAlex viene codificado como URL
            titulo = unquote(titulo)
        return {"idx": int(j), "id": d["id"], "titulo": titulo, "anio": d.get("anio"),
                "dominio": d["dominio"], "tema": d.get("topic"), "texto": d["texto"], "valor": round(float(valor), 3)}

    def buscar(self, q: str = "", idx: int | None = None, modo: str = "hibrido", k: int = 10) -> dict:
        t0 = time.perf_counter()
        if idx is not None:
            if not 0 <= idx < len(self.docs):
                raise ValueError(f"idx debe estar entre 0 y {len(self.docs) - 1}")
            texto, v = self.textos[idx], self.X[idx]
        else:
            texto = q.strip()
            if not texto:
                raise ValueError("escribe una consulta")
            v = self.modelo.encode([texto], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        top = recuperar(v, texto, self.X, self.textos, self.corpus, modo, excluir=idx,
                        indice=self.indice, bm25=self.bm25)[:k]
        ids, jac, nc = casi_duplicados(self.K, self.textos, texto, excluir=idx)
        return {"consulta": self.doc(idx, 1) if idx is not None else None,
                "resultados": [self.doc(j, self.X[j] @ v) for j in top],
                "duplicados": [self.doc(j, s) for j, s in zip(ids[:50], jac[:50])],
                "n_duplicados": int(len(ids)), "candidatos_lsh": int(nc),
                "n_docs": len(self.docs), "modo": modo, "segundos": round(time.perf_counter() - t0, 2)}


def manejador(b: Buscador, pagina: bytes):
    class H(BaseHTTPRequestHandler):
        def responder(self, codigo: int, cuerpo: bytes, tipo: str):
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                return self.responder(200, pagina, "text/html; charset=utf-8")
            if u.path.startswith("/img/"):
                f = Path(__file__).with_name("img") / Path(u.path).name  # .name evita salir de img/
                if f.suffix == ".jpg" and f.is_file():
                    return self.responder(200, f.read_bytes(), "image/jpeg")
            if u.path != "/api/buscar":
                return self.responder(404, b"no encontrado", "text/plain; charset=utf-8")
            p = {c: v[0] for c, v in parse_qs(u.query).items()}
            try:
                modo = p.get("modo", "hibrido")
                if modo not in ("hibrido", "significado", "palabras"):
                    raise ValueError("modo desconocido")
                r = b.buscar(p.get("q", ""), int(p["idx"]) if "idx" in p else None, modo,
                             max(1, min(50, int(p.get("k", 10)))))
                self.responder(200, json.dumps(r, ensure_ascii=False).encode(), "application/json")
            except ValueError as e:
                self.responder(400, json.dumps({"error": str(e)}, ensure_ascii=False).encode(), "application/json")

        def log_message(self, *a):
            pass

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/muestra/corpus_muestra.jsonl.gz")
    ap.add_argument("--emb", help="embeddings del corpus (.npy, mismo orden); sin esto se calculan")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 para aceptar visitas de otras máquinas")
    ap.add_argument("--puerto", type=int, default=8000)
    ap.add_argument("--no-abrir", action="store_true", help="no abrir el navegador")
    a = ap.parse_args()
    b = Buscador(a.corpus, a.emb)
    pagina = Path(__file__).with_name("app.html").read_bytes()
    srv = ThreadingHTTPServer((a.host, a.puerto), manejador(b, pagina))
    url = f"http://127.0.0.1:{a.puerto}"
    print(f"abierto en {url}  (Ctrl+C para cerrar)")
    if not a.no_abrir:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
