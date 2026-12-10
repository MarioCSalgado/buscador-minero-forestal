"""Calcula los embeddings de los resúmenes con all-MiniLM-L6-v2 (384 dimensiones, CPU).

    python src/embeddings.py                         # todo el corpus
    python src/embeddings.py --max 20000             # sólo los primeros 20 mil (prueba)

    # corpus ampliado, reusando los vectores ya calculados de los textos que se repiten
    python src/embeddings.py --corpus data/procesado/corpus_ampliado.jsonl.gz \
        --out data/procesado/embeddings_ampliado.npy \
        --reusar data/procesado/embeddings.npy --reusar-corpus data/procesado/corpus.jsonl.gz

Guarda <out> (float32, normalizados a norma 1, en el orden del corpus) y <out>_meta.json
(para el nombre por defecto: embeddings_meta.json) con el tiempo y cuántos resúmenes
superan el largo máximo del modelo (256 tokens: lo que sigue se ignora).

Procesa por partes y se puede reanudar. Las partes quedan en <out>_partes/ (una carpeta
por archivo de salida) junto a partes.json, que guarda el modelo, el tamaño de parte y un
hash de los textos de cada parte. Una parte guardada sólo se reusa si su hash y su número
de filas coinciden con los textos actuales; si no, se vuelve a calcular. Así no se pueden
mezclar partes de corpus distintos.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def leer_textos(ruta, maximo=0):
    with gzip.open(ruta, "rt", encoding="utf-8") as f:
        textos = [json.loads(x)["texto"] for x in f]
    return textos[:maximo] if maximo else textos


def hash_texto(t: str) -> bytes:
    return hashlib.sha1(t.encode("utf-8")).digest()


def hash_parte(textos) -> str:
    h = hashlib.sha1()
    for t in textos:
        h.update(hash_texto(t))
    return h.hexdigest()


def nombre_meta(out: Path) -> Path:
    return out.with_name(out.stem + "_meta.json")


def contar_tokens(modelo, textos, lote=2000):
    """Largo en tokens de cada texto (con [CLS] y [SEP]), sin cortar."""
    tok = modelo.tokenizer
    largos = []
    for s in range(0, len(textos), lote):
        enc = tok(textos[s:s + lote], add_special_tokens=True, truncation=False,
                  return_attention_mask=False, return_token_type_ids=False, verbose=False)
        largos.extend(len(x) for x in enc["input_ids"])
    return np.asarray(largos)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/procesado/corpus.jsonl.gz")
    ap.add_argument("--out", default="data/procesado/embeddings.npy")
    ap.add_argument("--modelo", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--parte", type=int, default=10000)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--reusar", default=None, help="embeddings ya calculados (.npy) con el mismo modelo")
    ap.add_argument("--reusar-corpus", default=None, help="corpus del que salen los embeddings de --reusar")
    a = ap.parse_args()
    if bool(a.reusar) != bool(a.reusar_corpus):
        ap.error("--reusar y --reusar-corpus van juntos")

    from sentence_transformers import SentenceTransformer
    import torch

    textos = leer_textos(a.corpus, a.max)
    n = len(textos)
    out = Path(a.out)
    partes = out.with_name(out.stem + "_partes")
    partes.mkdir(parents=True, exist_ok=True)
    man_ruta = partes / "partes.json"
    man = json.loads(man_ruta.read_text()) if man_ruta.exists() else {}
    if man.get("modelo") != a.modelo or man.get("parte") != a.parte:
        man = {"modelo": a.modelo, "parte": a.parte, "hashes": {}}

    viejo = None
    if a.reusar:
        Ev = np.load(a.reusar, mmap_mode="r")
        tv = leer_textos(a.reusar_corpus)
        if len(tv) < len(Ev):
            raise SystemExit(f"{a.reusar} tiene {len(Ev)} filas y {a.reusar_corpus} sólo {len(tv)} textos")
        tv = tv[:len(Ev)]
        viejo = (Ev, {hash_texto(t): i for i, t in enumerate(tv)})
        print(f"reusando {len(Ev)} vectores de {a.reusar}", flush=True)

    modelo = SentenceTransformer(a.modelo, device="cpu")
    dim = (modelo.get_embedding_dimension() if hasattr(modelo, "get_embedding_dimension")
           else modelo.get_sentence_embedding_dimension())
    print(f"{n} textos; modelo {a.modelo}; hilos torch = {torch.get_num_threads()}; "
          f"largo máximo = {modelo.max_seq_length} tokens; partes en {partes}", flush=True)

    t_total, n_calc, n_reus = 0.0, 0, 0
    for s in range(0, n, a.parte):
        sub = textos[s:s + a.parte]
        f = partes / f"{s:07d}.npy"
        h = hash_parte(sub)
        if f.exists() and man["hashes"].get(str(s)) == h:
            if np.load(f, mmap_mode="r").shape[0] == len(sub):
                continue
        E = np.zeros((len(sub), dim), dtype=np.float32)
        falta = np.ones(len(sub), dtype=bool)
        if viejo is not None:
            Ev, idx = viejo
            fila = np.array([idx.get(hash_texto(t), -1) for t in sub])
            ok = fila >= 0
            E[ok] = Ev[fila[ok]]
            falta = ~ok
            n_reus += int(ok.sum())
        if falta.any():
            t0 = time.perf_counter()
            E[falta] = modelo.encode([t for t, m in zip(sub, falta) if m], batch_size=a.lote,
                                     normalize_embeddings=True, convert_to_numpy=True,
                                     show_progress_bar=False).astype(np.float32)
            dt = time.perf_counter() - t0
            t_total += dt
            n_calc += int(falta.sum())
            vel = f"{falta.sum() / dt:.0f} textos/s"
        else:
            vel = "todo reusado"
        np.save(f, E)
        man["hashes"][str(s)] = h
        man_ruta.write_text(json.dumps(man, indent=1))
        print(f"  {s + len(sub)}/{n}  ({vel})", flush=True)

    E = np.concatenate([np.load(partes / f"{s:07d}.npy") for s in range(0, n, a.parte)])
    assert E.shape[0] == n
    np.save(out, E)

    largos = contar_tokens(modelo, textos)
    lim = modelo.max_seq_length
    meta = {"n": n, "dim": int(E.shape[1]), "modelo": a.modelo, "corpus": a.corpus,
            "segundos_esta_corrida": t_total, "calculados_esta_corrida": n_calc,
            "reusados_esta_corrida": n_reus, "MB": E.nbytes / 2**20,
            "tokens": {"largo_maximo_modelo": lim, "promedio": float(largos.mean()),
                       "mediana": float(np.median(largos)), "p90": float(np.percentile(largos, 90)),
                       "fraccion_cortados": float((largos > lim).mean()),
                       "fraccion_tokens_perdidos": float(np.clip(largos - lim, 0, None).sum() / largos.sum())}}
    nombre_meta(out).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
