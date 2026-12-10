"""Limpia los resúmenes descargados y arma un único corpus.

Uso:
    python src/limpiar.py                       # data/raw/*.jsonl.gz -> data/procesado/corpus.jsonl.gz
    python src/limpiar.py --muestra 2000        # además escribe data/muestra/corpus_muestra.jsonl.gz
    python src/limpiar.py --raw data/raw data/raw_otros_tipos --out data/procesado/corpus_ampliado.jsonl.gz

Con varias carpetas --raw, se leen en ese orden: si la primera es la del corpus original, los
primeros documentos del corpus ampliado son los mismos y en el mismo orden (sirve para reusar
los embeddings ya calculados).

Reglas (se informa cuántos documentos saca cada una):
  1. id repetido (el mismo trabajo bajado dos veces)                 -> se queda uno
  2. HTML y entidades (&amp;, <jats:p>), prefijo "Abstract:"          -> se limpian
  3. menos de 40 palabras (títulos, códigos, "Introduction to ...")   -> fuera
  4. no está en inglés aunque OpenAlex diga "en" (chino, ruso, ...)   -> fuera
  5. tipo que no es texto técnico (dataset, other, editorial, ...)    -> fuera
     Sólo afecta al corpus ampliado: el original trae sólo artículos. Las fichas de datasets
     (p. ej. 2 mil "Occurrence Download" de GBIF) y los registros de bancos de germoplasma
     son metadatos con plantilla, no resúmenes.
  Los textos repetidos NO se sacan aquí: son justamente lo que debe encontrar MinHash + LSH.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import html
import json
import random
import re
from pathlib import Path

MIN_PALABRAS = 40
TIPOS_TEXTO = {"article", "conference-paper", "book-chapter", "report", "dissertation", "preprint",
               "review", "book", "conference-abstract"}
STOP = {"the", "of", "and", "in", "to", "a", "is", "for", "with", "on", "by", "was", "are", "were", "this", "that"}
_TAG = re.compile(r"<[^>]+>")
_PREFIJO = re.compile(r"^\s*(abstract|summary|resumen)\s*[:.\-—]?\s*", re.I)
_ESP = re.compile(r"\s+")
_PAL = re.compile(r"[A-Za-z]+")


def normalizar(t: str) -> str:
    t = html.unescape(_TAG.sub(" ", t))
    t = _PREFIJO.sub("", t)
    return _ESP.sub(" ", t).strip()


def es_ingles(t: str) -> bool:
    letras = sum(ch.isalpha() for ch in t)
    if letras == 0:
        return False
    latinas = sum(ch.isascii() and ch.isalpha() for ch in t)
    if latinas / letras < 0.9:
        return False
    pal = [p.lower() for p in _PAL.findall(t)]
    return bool(pal) and sum(p in STOP for p in pal) / len(pal) >= 0.08


def leer(raws: list[Path]):
    for f in (f for raw in raws for f in sorted(raw.glob("openalex_*.jsonl.gz"))):
        with gzip.open(f, "rt", encoding="utf-8") as fi:
            for linea in fi:
                yield json.loads(linea)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="+", default=["data/raw"], help="una o más carpetas, en orden")
    ap.add_argument("--out", default="data/procesado/corpus.jsonl.gz")
    ap.add_argument("--muestra", type=int, default=0, help="tamaño de la muestra para el repositorio")
    ap.add_argument("--semilla", type=int, default=1)
    a = ap.parse_args()

    motivos = collections.Counter()
    vistos, docs = set(), []
    for w in leer([Path(r) for r in a.raw]):
        motivos["leidos"] += 1
        if w["id"] in vistos:
            motivos["id_repetido"] += 1
            continue
        vistos.add(w["id"])
        if w.get("tipo", "article") not in TIPOS_TEXTO:
            motivos["tipo_no_texto"] += 1
            continue
        texto = normalizar(w["resumen"])
        if len(texto.split()) < MIN_PALABRAS:
            motivos["muy_corto"] += 1
            continue
        if not es_ingles(texto):
            motivos["no_ingles"] += 1
            continue
        w["texto"] = texto
        w["titulo"] = normalizar(w.get("titulo") or "")
        del w["resumen"]
        docs.append(w)

    for i, d in enumerate(docs):
        d["idx"] = i
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as fo:
        for d in docs:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")

    repetidos = collections.Counter(d["texto"].lower() for d in docs)
    por_dom = collections.Counter(d["dominio"] for d in docs)
    por_tipo = collections.Counter(d.get("tipo", "article") for d in docs)
    resumen = {
        **motivos,
        "quedan": len(docs),
        "por_dominio": dict(por_dom),
        "por_tipo": dict(por_tipo.most_common()),
        "textos_identicos_grupos": sum(1 for k in repetidos.values() if k > 1),
        "textos_identicos_docs": sum(k for k in repetidos.values() if k > 1),
        "palabras_promedio": round(sum(len(d["texto"].split()) for d in docs) / max(len(docs), 1), 1),
    }
    # el corpus original conserva el nombre de siempre; los demás, uno propio para no pisarlo
    nombre = "limpieza_resumen.json" if out.name == "corpus.jsonl.gz" else out.name.split(".")[0] + "_limpieza.json"
    if len(a.raw) > 1 or a.raw != ["data/raw"]:
        resumen["carpetas_raw"] = a.raw
    Path(out.parent / nombre).write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(json.dumps(resumen, indent=2, ensure_ascii=False))

    if a.muestra:
        random.seed(a.semilla)
        m = random.sample(docs, min(a.muestra, len(docs)))
        fm = Path("data/muestra/corpus_muestra.jsonl.gz")
        fm.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(fm, "wt", encoding="utf-8") as fo:
            for i, d in enumerate(m):
                fo.write(json.dumps({**d, "idx": i}, ensure_ascii=False) + "\n")
        print(f"muestra: {len(m)} documentos en {fm}")


if __name__ == "__main__":
    main()
