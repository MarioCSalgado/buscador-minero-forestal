"""Consulta el sistema: resúmenes parecidos por significado y casi duplicados de un texto.

    # con los datos de ejemplo (los embeddings salen de la prueba rápida del readme)
    python src/buscar.py --idx 0 --emb prueba/embeddings.npy
    python src/buscar.py "copper flotation recovery from tailings" --emb prueba/embeddings.npy

    # con el corpus completo
    python src/buscar.py --id W2034567890 --corpus data/procesado/corpus.jsonl.gz --emb data/procesado/embeddings.npy

La consulta es un texto libre o un documento del corpus (--idx posición, --id de OpenAlex).
  Parecidos (--modo hibrido, por defecto): une con Reciprocal Rank Fusion los 1000 mejores por
                   significado (SimHash de 256 bits reordenado con el coseno exacto) y los
                   1000 mejores por palabras (BM25). --modo significado|palabras usa una sola.
  Casi duplicados: MinHash (128 permutaciones) + LSH por bandas (b=32, r=4); los candidatos
                   se verifican con el Jaccard exacto de los shingles de 3 palabras (J >= 0,5).
Sin --emb, los embeddings del corpus se calculan al momento (sólo conviene con la muestra).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

import numpy as np

import lshbloom as lb
import minhash_lsh as ml
from hibrido import firma_corpus, recuperar

MODELO = "sentence-transformers/all-MiniLM-L6-v2"
ORDEN = {"hibrido": "RRF de significado y BM25", "significado": "coseno", "palabras": "BM25"}


def claves_lsh(textos: list[str], b: int = 32, r: int = 4) -> np.ndarray:
    """Claves de las b bandas de la firma MinHash (128 permutaciones) de cada texto, (n, b)."""
    return lb.claves_bandas(ml.MinHasher(128).firmas(ml.shingles_lote(textos)), b, r)


def claves_lsh_corpus(textos: list[str], corpus: str, b: int = 32, r: int = 4) -> np.ndarray:
    """claves_lsh guardadas en <corpus>.lsh<b>x<r>.npz; se rehacen si el corpus cambió."""
    ruta, firma = f"{corpus}.lsh{b}x{r}.npz", firma_corpus(corpus, len(textos))
    if os.path.exists(ruta):
        z = np.load(ruta)
        if np.array_equal(z["firma"], firma):
            return z["claves"]
    K = claves_lsh(textos, b, r)
    np.savez(ruta, firma=firma, claves=K)
    return K


def casi_duplicados(K: np.ndarray, textos: list[str], consulta: str, b: int = 32, r: int = 4,
                    t: float = 0.5, excluir: int | None = None):
    """Textos que comparten una banda LSH (claves K) con la consulta y tienen Jaccard exacto >= t.

    Sólo se calculan los shingles de los candidatos. Devuelve (ids, jaccard) ordenados de mayor
    a menor Jaccard, y cuántos candidatos se verificaron.
    """
    cand = np.flatnonzero((K == claves_lsh([consulta], b, r)[0]).any(axis=1))
    if excluir is not None:
        cand = cand[cand != excluir]
    S = [ml.shingles(textos[j]) for j in cand] + [ml.shingles(consulta)]
    jac = ml.jaccard_exacto(S, np.arange(len(cand)), np.full(len(cand), len(cand)))
    ok = jac >= t
    orden = np.argsort(-jac[ok], kind="stable")
    return cand[ok][orden], jac[ok][orden], len(cand)


def embeddings(textos: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    modelo = SentenceTransformer(MODELO, device="cpu")
    return modelo.encode(textos, batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                         show_progress_bar=len(textos) > 1).astype(np.float32)


def fila(d: dict, valor: str) -> str:
    return f"  {valor}  {d['dominio']:8s} {d.get('anio') or '':4}  {d['id']:12s} {d.get('titulo', '')[:80]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("texto", nargs="?", help="texto de la consulta (o usar --idx / --id)")
    ap.add_argument("--idx", type=int, help="posición del documento en el corpus")
    ap.add_argument("--id", help="id de OpenAlex del documento (p. ej. W2034567890)")
    ap.add_argument("--corpus", default="data/muestra/corpus_muestra.jsonl.gz")
    ap.add_argument("--emb", help="embeddings del corpus (.npy, mismo orden); sin esto se calculan")
    ap.add_argument("--k", type=int, default=10, help="cuántos documentos parecidos mostrar")
    ap.add_argument("--modo", choices=["hibrido", "significado", "palabras"], default="hibrido")
    ap.add_argument("--t", type=float, default=0.5, help="Jaccard mínimo para casi duplicado")
    a = ap.parse_args()
    if sum(x is not None for x in (a.texto, a.idx, a.id)) != 1:
        ap.error("dar exactamente una consulta: un texto, --idx o --id")

    with gzip.open(a.corpus, "rt", encoding="utf-8") as f:
        docs = [json.loads(x) for x in f]
    n = len(docs)
    i = a.idx
    if a.id is not None:
        i = next((j for j, d in enumerate(docs) if d["id"] == a.id), None)
        if i is None:
            sys.exit(f"no hay ningún documento con id {a.id} en {a.corpus}")
    if i is not None and not 0 <= i < n:
        sys.exit(f"--idx debe estar entre 0 y {n - 1}")
    texto = docs[i]["texto"] if i is not None else a.texto

    if a.emb:
        X = np.load(a.emb).astype(np.float32)
        if len(X) != n:
            sys.exit(f"{a.emb} tiene {len(X)} vectores y {a.corpus} {n} documentos: no son del mismo corpus")
        q = X[i] if i is not None else embeddings([texto])[0]
    else:
        print(f"calculando los embeddings de {n} documentos (usar --emb para no repetirlo)...", file=sys.stderr)
        E = embeddings([d["texto"] for d in docs] + ([texto] if i is None else []))
        X = E[:n]
        q = X[i] if i is not None else E[n]

    print("CONSULTA" + (f" (documento {i})" if i is not None else ""))
    if i is not None:
        print(fila(docs[i], "     "))
    else:
        print(f"  {texto[:110]}")

    textos = [d["texto"] for d in docs]
    top = recuperar(q, texto, X, textos, a.corpus, a.modo, excluir=i)[:a.k]
    print(f"\nMÁS PARECIDOS, modo {a.modo} (orden: {ORDEN[a.modo]}; valor = coseno; de {n} documentos)")
    for j in top:
        print(fila(docs[j], f"{X[j] @ q:.3f}"))

    ids, jac, nc = casi_duplicados(claves_lsh_corpus(textos, a.corpus), textos, texto, t=a.t, excluir=i)
    print(f"\nCASI DUPLICADOS (Jaccard de shingles de 3 palabras >= {a.t}; "
          f"LSH propuso {nc} candidatos de {n})")
    for j, v in zip(ids, jac):
        print(fila(docs[j], f"{v:.3f}"))
    if len(ids) == 0:
        print("  ninguno")


if __name__ == "__main__":
    main()
