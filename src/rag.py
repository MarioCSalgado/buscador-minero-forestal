"""Pregunta en lenguaje natural -> respuesta de Claude citando resúmenes del corpus (RAG).

    python src/rag.py "¿qué métodos se usan para recuperar cobre de relaves?" --emb prueba/embeddings.npy
    python src/rag.py "..." --corpus data/procesado/corpus.jsonl.gz --emb data/procesado/embeddings.npy
    python src/rag.py "..." --emb prueba/embeddings.npy --sin-llm      # sólo muestra lo recuperado

1. Recuperar (--modo hibrido, por defecto): dos listas de 1000, una por significado (SimHash
   256 bits + reordenar con el coseno exacto, ver hibrido.py) y otra por palabras (BM25),
   unidas con Reciprocal Rank Fusion (puntaje = suma de 1/(20 + puesto), ver exp_hibrido.py). Se toman las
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
import sys

import numpy as np

import minhash_lsh as ml
from buscar import embeddings, fila
from hibrido import recuperar

MODELO_LLM = "claude-opus-5-5"
SISTEMA = ("Respondes preguntas sobre literatura técnica de minería y ciencias forestales usando sólo "
           "los resúmenes entregados. Responde en el idioma de la pregunta, en pocos párrafos. Si los "
           "resúmenes no alcanzan para responder, dilo y explica qué falta; no completes con "
           "conocimiento propio.")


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
    q = embeddings([a.pregunta])[0]
    orden = recuperar(q, a.pregunta, X, textos, a.corpus, a.modo)
    elegidos = sin_duplicados(orden[:a.candidatos], textos, a.k)
    print(f"RECUPERADOS, modo {a.modo} ({len(elegidos)} de {a.candidatos} candidatos, sin casi duplicados)")
    for n, j in enumerate(elegidos, 1):
        print(f"[{n}]" + fila(docs[j], f"{X[j] @ q:.3f}"))
    if not a.sin_llm:
        responder(a.pregunta, [docs[j] for j in elegidos])


if __name__ == "__main__":
    main()
