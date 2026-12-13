"""Búsqueda híbrida: qué parámetros de RRF usar (k y peso de BM25).

    python src/exp_hibrido.py      # corpus de artículos, 1000 consultas, ~2 min

Sin juicios de relevancia usamos dos aproximaciones:
  1. Búsqueda de un documento conocido: la consulta es el título de un resumen y el acierto
     es encontrar ese resumen (o uno de texto idéntico) en el top-10. Mide recall@10 y MRR@10.
     Favorece a BM25, porque las palabras del título suelen estar en el resumen.
  2. Consultas de ejemplo: cuántos del top-10 mencionan los dos temas de la consulta
     (p. ej. eucalipto e incendio), contado con expresiones regulares sobre el texto.
Escribe resultados/busqueda/hibrido.csv y hibrido_ejemplos.csv.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from buscar import embeddings
from hibrido import BM25, rrf
from simhash import FirmasHamming

EJEMPLOS = {  # consulta: expresiones que deben aparecer todas en el texto para contar
    "copper recovery from flotation tailings": [r"\bcopper\b", r"\btailings?\b"],
    "wildfire risk in eucalyptus plantations": [r"eucalypt", r"\b(wild)?fires?\b|\bburn"],
    "slope stability analysis in open pit mines": [r"\bslopes?\b", r"open.pit"],
    "carbon sequestration in tropical forest soils": [r"\bcarbon\b", r"\bsoils?\b", r"tropic"],
}
CONFIGS = [("significado", None, None), ("palabras", None, None)] + [
    (f"rrf k={k} peso_bm25={w}", k, w) for k in (60, 20, 5) for w in (1.0, 0.5, 0.25)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/procesado/corpus.jsonl.gz")
    ap.add_argument("--emb", default="data/procesado/embeddings.npy")
    ap.add_argument("--consultas", type=int, default=1000)
    ap.add_argument("--res", default="resultados/busqueda")
    a = ap.parse_args()

    with gzip.open(a.corpus, "rt", encoding="utf-8") as f:
        docs = [json.loads(x) for x in f]
    textos = [d["texto"] for d in docs]
    X = np.load(a.emb).astype(np.float32)
    F = FirmasHamming(X.shape[1], 256).indexar(X)
    B = BM25.de_corpus(textos, a.corpus)
    m = 1000

    def listas(consultas):
        Q = embeddings(consultas)
        for c, q in zip(consultas, Q):
            s = B.puntajes(c)
            top = np.argpartition(-s, m)[:m]
            top = top[np.argsort(-s[top], kind="stable")]
            yield F.buscar(q, m, reordenar=m, X=X).tolist(), top[s[top] > 0].tolist()

    def ordenar(densa, bm25, nombre, k, w):
        if nombre == "significado":
            return densa
        if nombre == "palabras":
            return bm25
        return rrf([densa, bm25], k, [1.0, w])

    # 1. documento conocido: título -> su resumen (los de texto idéntico también valen)
    rng = np.random.default_rng(1)
    por_texto: dict[str, list[int]] = {}
    for i, t in enumerate(textos):
        por_texto.setdefault(t, []).append(i)
    validos = [i for i, d in enumerate(docs) if len((d.get("titulo") or "").split()) >= 4
               and (d.get("titulo") or "").lower() not in textos[i].lower()[:len(d["titulo"]) + 5]]
    elegidos = rng.choice(validos, a.consultas, replace=False)
    titulos = [docs[i]["titulo"] for i in elegidos]
    filas = {n: [] for n, _, _ in CONFIGS}
    for i, (densa, bm25) in zip(elegidos, listas(titulos)):
        buenos = set(por_texto[textos[i]])
        for n, k, w in CONFIGS:
            top = ordenar(densa, bm25, n, k, w)[:10]
            pos = next((p for p, j in enumerate(top, 1) if j in buenos), None)
            filas[n].append((pos is not None, 1 / pos if pos else 0.0))
    tabla = pd.DataFrame([{"config": n, "k": k, "peso_bm25": w,
                           "recall@10": np.mean([r for r, _ in filas[n]]),
                           "mrr@10": np.mean([x for _, x in filas[n]])} for n, k, w in CONFIGS])

    # 2. consultas de ejemplo: cuántos del top-10 tratan los dos temas
    ej = []
    for (c, pats), (densa, bm25) in zip(EJEMPLOS.items(), listas(list(EJEMPLOS))):
        for n, k, w in CONFIGS:
            top = ordenar(densa, bm25, n, k, w)[:10]
            ej.append({"consulta": c, "config": n,
                       "temas_en_top10": sum(all(re.search(p, textos[j].lower()) for p in pats) for j in top)})
    ej = pd.DataFrame(ej)
    tabla = tabla.merge(ej.pivot(index="config", columns="consulta", values="temas_en_top10")
                        .rename(columns=lambda c: " ".join(c.split()[:2])), on="config")

    out = Path(a.res)
    out.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(out / "hibrido.csv", index=False)
    ej.to_csv(out / "hibrido_ejemplos.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tabla.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
