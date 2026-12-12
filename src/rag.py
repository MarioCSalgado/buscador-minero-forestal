"""Pregunta en lenguaje natural -> respuesta de Claude citando resúmenes del corpus (RAG).

    python src/rag.py "¿qué métodos se usan para recuperar cobre de relaves?" --emb prueba/embeddings.npy
    python src/rag.py "..." --corpus data/procesado/corpus.jsonl.gz --emb data/procesado/embeddings.npy
    python src/rag.py "..." --emb prueba/embeddings.npy --sin-llm      # sólo muestra lo recuperado

1. Recuperar (--modo hibrido, por defecto): dos listas de 1000, una por significado (SimHash
   256 bits + reordenar con el coseno exacto, igual que buscar.py) y otra por palabras (BM25),
   unidas con Reciprocal Rank Fusion (puntaje = suma de 1/(60 + puesto)). Se toman las
   --candidatos primeras. --modo significado o palabras usa sólo una de las dos listas.
2. Quitar casi duplicados: se recorren en orden y se descarta el que tenga Jaccard de shingles
   >= 0,5 con uno ya elegido (el corpus tiene grupos de hasta 452 copias), hasta juntar --k.
3. Generar: los --k resúmenes van a Claude como documentos con citas activadas; la respuesta
   marca cada afirmación con [n] = número del resumen.

Requiere credenciales de la API de Anthropic (`ant auth login` o ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from array import array

import numpy as np
from scipy import sparse

import minhash_lsh as ml
from buscar import embeddings, fila
from simhash import FirmasHamming

MODELO_LLM = "claude-opus-5-5"
SISTEMA = ("Respondes preguntas sobre literatura técnica de minería y ciencias forestales usando sólo "
           "los resúmenes entregados. Responde en el idioma de la pregunta, en pocos párrafos. Si los "
           "resúmenes no alcanzan para responder, dilo y explica qué falta; no completes con "
           "conocimiento propio.")


class BM25:
    """BM25 (Okapi) sobre los tokens de minhash_lsh.tokenizar."""

    def __init__(self, textos: list[str], k1: float = 1.2, b: float = 0.75):
        self.vocab: dict[str, int] = {}
        cols, fin = array("i"), array("q", [0])
        for t in textos:
            cols.extend(self.vocab.setdefault(w, len(self.vocab)) for w in ml.tokenizar(t))
            fin.append(len(cols))
        largo = np.diff(fin).astype(np.float32)
        tf = sparse.csr_matrix((np.ones(len(cols), np.float32), np.frombuffer(cols, np.int32), np.frombuffer(fin, np.int64)),
                               shape=(len(textos), len(self.vocab)))
        tf.sum_duplicates()
        n_doc = np.repeat(largo / max(largo.mean(), 1), np.diff(tf.indptr))
        tf.data = tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * n_doc))
        self.W = tf.tocsc()
        df = np.diff(self.W.indptr)
        self.idf = np.log(1 + (len(textos) - df + 0.5) / (df + 0.5)).astype(np.float32)

    @classmethod
    def de_corpus(cls, textos: list[str], corpus: str) -> "BM25":
        """Lee el índice de <corpus>.bm25.npz; si falta o el corpus cambió, lo arma y lo guarda."""
        ruta = corpus + ".bm25.npz"
        st = os.stat(corpus)
        firma = np.array([st.st_size, st.st_mtime_ns, len(textos)], np.int64)
        if os.path.exists(ruta):
            z = np.load(ruta)
            if np.array_equal(z["firma"], firma):
                self = cls.__new__(cls)
                self.W = sparse.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["forma"]))
                self.idf = z["idf"]
                palabras = z["vocab"].tobytes().decode().split("\n")  # los tokens son [a-z0-9]+
                self.vocab = dict(zip(palabras, range(len(palabras))))
                return self
        self = cls(textos)
        palabras = "\n".join(self.vocab).encode()  # dict conserva el orden de inserción = id
        np.savez(ruta, firma=firma, data=self.W.data, indices=self.W.indices, indptr=self.W.indptr,
                 forma=np.array(self.W.shape), idf=self.idf, vocab=np.frombuffer(palabras, np.uint8))
        return self

    def puntajes(self, consulta: str) -> np.ndarray:
        c = sorted({self.vocab[w] for w in ml.tokenizar(consulta) if w in self.vocab})
        return self.W[:, c] @ self.idf[c] if c else np.zeros(self.W.shape[0], np.float32)


def rrf(listas, k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: ordena por la suma de 1/(k + puesto) en cada lista."""
    p: dict[int, float] = {}
    for lista in listas:
        for puesto, j in enumerate(lista, 1):
            p[int(j)] = p.get(int(j), 0) + 1 / (k + puesto)
    return sorted(p, key=p.get, reverse=True)


def sin_duplicados(orden, textos: list[str], k: int, t: float = 0.5) -> list[int]:
    """Los primeros k de `orden` cuyo Jaccard de shingles con todos los ya elegidos es < t."""
    elegidos, S = [], []
    for j in orden:
        s = ml.shingles(textos[j])
        if all(len(np.intersect1d(s, e, assume_unique=True)) / len(np.union1d(s, e)) < t for e in S):
            elegidos.append(int(j))
            S.append(s)
            if len(elegidos) == k:
                break
    return elegidos


def responder(pregunta: str, docs: list[dict]) -> None:
    import anthropic
    contenido = [{"type": "document",
                  "source": {"type": "text", "media_type": "text/plain", "data": d["texto"]},
                  "title": f"[{n}] {d.get('titulo', '')} ({d.get('anio') or 's/a'}, {d['id']})",
                  "citations": {"enabled": True}}
                 for n, d in enumerate(docs, 1)]
    contenido.append({"type": "text", "text": pregunta})
    client = anthropic.Anthropic()
    try:
        with client.beta.messages.stream(
            model=MODELO_LLM, max_tokens=16000, system=SISTEMA,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": contenido}],
        ) as stream:
            r = stream.get_final_message()
    except anthropic.AuthenticationError:
        sys.exit("sin credenciales válidas: correr `ant auth login` o definir ANTHROPIC_API_KEY")
    except anthropic.APIConnectionError:
        sys.exit("no se pudo conectar con la API de Anthropic")
    except anthropic.APIStatusError as e:
        sys.exit(f"error de la API ({e.status_code}): {e.message}")
    if r.stop_reason == "refusal":
        sys.exit("el modelo se negó a responder esta pregunta")
    texto = ""
    for b in r.content:
        if b.type == "text":
            texto += b.text
            refs = sorted({c.document_index + 1 for c in (b.citations or [])})
            texto += "".join(f"[{n}]" for n in refs)
    print("\nRESPUESTA\n" + texto.strip())
    if r.stop_reason == "max_tokens":
        print("\n(respuesta cortada por max_tokens)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pregunta")
    ap.add_argument("--corpus", default="data/muestra/corpus_muestra.jsonl.gz")
    ap.add_argument("--emb", required=True, help="embeddings del corpus (.npy, mismo orden)")
    ap.add_argument("--k", type=int, default=8, help="resúmenes que se le pasan al modelo")
    ap.add_argument("--candidatos", type=int, default=50, help="vecinos de donde se eligen los k")
    ap.add_argument("--modo", choices=["hibrido", "significado", "palabras"], default="hibrido")
    ap.add_argument("--sin-llm", action="store_true", help="sólo recuperar, sin llamar a la API")
    a = ap.parse_args()

    with gzip.open(a.corpus, "rt", encoding="utf-8") as f:
        docs = [json.loads(x) for x in f]
    X = np.load(a.emb).astype(np.float32)
    if len(X) != len(docs):
        sys.exit(f"{a.emb} tiene {len(X)} vectores y {a.corpus} {len(docs)} documentos: no son del mismo corpus")

    textos = [d["texto"] for d in docs]
    m = min(1000, len(X) - 1)
    q = embeddings([a.pregunta])[0]
    listas = []
    if a.modo != "palabras":
        listas.append(FirmasHamming(X.shape[1], 256).indexar(X).buscar(q, m, reordenar=m, X=X))
    if a.modo != "significado":
        s = BM25.de_corpus(textos, a.corpus).puntajes(a.pregunta)
        top = np.argpartition(-s, m)[:m]
        top = top[np.argsort(-s[top], kind="stable")]
        listas.append(top[s[top] > 0])  # sin documentos que no comparten ninguna palabra
    elegidos = sin_duplicados(rrf(listas)[:a.candidatos], textos, a.k)
    print(f"RECUPERADOS, modo {a.modo} ({len(elegidos)} de {a.candidatos} candidatos, sin casi duplicados)")
    for n, j in enumerate(elegidos, 1):
        print(f"[{n}]" + fila(docs[j], f"{X[j] @ q:.3f}"))
    if not a.sin_llm:
        responder(a.pregunta, [docs[j] for j in elegidos])


if __name__ == "__main__":
    main()
