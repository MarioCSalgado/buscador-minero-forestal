"""Pruebas de los algoritmos propios (unos segundos, sin datos ni internet).

    python src/pruebas.py

Cada prueba compara el método aproximado con lo que dice la teoría o con el cálculo exacto.
Termina con un error (AssertionError) si alguna falla.
"""
from __future__ import annotations

import gzip
import os
import random
import tempfile
from pathlib import Path

import numpy as np

import lshbloom as lb
import minhash_lsh as ml
import sinteticos
from descargar_openalex import guardar_pagina, recortar
from buscar import casi_duplicados, claves_lsh, claves_lsh_corpus
from exp_duplicados import tamanos_grupos
from hibrido import BM25, recuperar, rrf
from rag import sin_duplicados
from simhash import FirmasHamming, IndiceLSH

rng = np.random.default_rng(0)
TEXTO = ("The ore was processed in a flotation circuit to recover copper and molybdenum from the "
         "tailings of an abandoned mine. Recovery improved when the pulp density was reduced. "
         "Results suggest that reprocessing old tailings is economically viable in central Chile.")
OTRO = ("Canopy cover of a radiata pine plantation was estimated with airborne lidar and compared "
        "with field plots. The lidar model explained most of the variance in basal area and stand volume.")


def prueba_shingles():
    s = ml.shingles(TEXTO)
    assert s.dtype == ml.SH and np.all(np.diff(s.astype(np.int64)) > 0), "deben ser únicos y ordenados"
    assert np.array_equal(s, ml.shingles(TEXTO.upper())), "no deben depender de mayúsculas"
    assert len(s) == len(ml.tokenizar(TEXTO)) - 2, "un shingle por cada 3 palabras seguidas"
    assert len(ml.shingles(TEXTO, 6, "caracteres")) > len(s)


def prueba_minhash_estima_jaccard():
    A = np.unique(rng.integers(0, 2**31 - 1, 400)).astype(ml.SH)
    B = np.unique(np.concatenate([A[:300], rng.integers(0, 2**31 - 1, 100).astype(ml.SH)]))
    S, i, j = [A, B], np.array([0]), np.array([1])
    exacto = ml.jaccard_exacto(S, i, j)[0]
    estimado = ml.jaccard_estimado(ml.MinHasher(512).firmas(S), i, j)[0]
    assert abs(exacto - 0.6) < 1e-9
    assert abs(estimado - exacto) < 0.1, (estimado, exacto)  # desv. estándar ~ 0,02 con 512 permutaciones


def prueba_lsh_candidatos():
    S = [ml.shingles(t) for t in [TEXTO, TEXTO, OTRO, TEXTO + " Copyright 2020 Elsevier."]]
    ci, cj, _ = ml.candidatos_lsh(ml.MinHasher().firmas(S), 32, 4)
    pares = set(zip(ci.tolist(), cj.tolist()))
    assert {(0, 1), (0, 3), (1, 3)} <= pares, pares  # idénticos y copia con aviso: J alto
    assert not any(2 in p for p in pares), "el texto sin relación no debe ser candidato"
    assert abs(ml.prob_candidato(ml.umbral_aprox(32, 4), 32, 4) - 0.63) < 0.05  # curva S en su umbral


def prueba_bloom_sin_falsos_negativos():
    K = rng.integers(0, 50000, (20000, 8)).astype(np.uint64)
    tabla, _ = lb.dedup_tabla(K, lote=1000)
    bloom, info = lb.dedup_bloom(K, 0.01, lote=1000)
    assert np.all(bloom >= tabla), "Bloom debe marcar todo lo que marca la tabla exacta"
    assert (bloom & ~tabla).sum() <= 3 * max(1.0, 0.01 * (~tabla).sum()), "demasiados falsos positivos"
    f = lb.FiltroBloom(*lb.tamano_optimo(1000, 0.01))
    claves = np.arange(1000, dtype=np.uint64)
    f.agregar(claves)
    assert f.contiene(claves).all()


def prueba_simhash_estima_angulo():
    X = rng.standard_normal((2, 384)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    F = FirmasHamming(384, 4096).indexar(X)
    frac = F.hamming(F.codigos[0])[1] / 4096
    assert abs(frac - np.arccos(X[0] @ X[1]) / np.pi) < 0.04  # P(bit distinto) = ángulo / pi


def prueba_busqueda():
    X = rng.standard_normal((5000, 384)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    q = 7
    exacto = set(np.argsort(-(X @ X[q]))[1:11].tolist())
    # reordenando todos con el coseno exacto, SimHash debe dar el top-10 exacto
    top = FirmasHamming(384, 256).indexar(X).buscar(X[q], 10, reordenar=len(X) - 1, X=X, excluir=q)
    assert set(top.tolist()) == exacto
    I = IndiceLSH(384, 10, 4).indexar(X)
    c1, c16 = set(I.candidatos(X[q], 1).tolist()), set(I.candidatos(X[q], 16).tolist())
    assert q in c1 and c1 <= c16 and len(c16) > len(c1), "multi-probe revisa los mismos baldes y otros más"


def prueba_casi_duplicados():
    textos = [TEXTO, OTRO] + [sinteticos.variante(TEXTO, "aviso", 0, random.Random(1), [])]
    ids, jac, _ = casi_duplicados(claves_lsh(textos), textos, TEXTO, excluir=0)
    assert ids.tolist() == [2] and 0.5 <= jac[0] < 1, (ids, jac)
    with tempfile.TemporaryDirectory() as d:  # las claves guardadas son las mismas
        corpus = os.path.join(d, "c.jsonl.gz")
        open(corpus, "w").close()
        assert np.array_equal(claves_lsh_corpus(textos, corpus), claves_lsh_corpus(textos, corpus))
        assert os.path.exists(corpus + ".lsh32x4.npz")
    # grupos: 0-1-2 encadenados por pares, 3 y 4 solos
    assert sorted(tamanos_grupos(5, np.array([0, 1]), np.array([1, 2]))) == [1, 1, 3]


def prueba_rag_sin_duplicados():
    copia = sinteticos.variante(TEXTO, "aviso", 0, random.Random(1), [])
    textos = [TEXTO, copia, OTRO, TEXTO]
    assert sin_duplicados([0, 1, 3, 2], textos, k=3) == [0, 2]  # las copias de 0 se saltan


def prueba_bm25_y_rrf():
    textos = ["copper flotation tailings copper", "gold ore milling", "copper prices", "forest soil carbon"]
    s = BM25(textos).puntajes("copper tailings")
    assert s.argmax() == 0 and s[2] > 0 and s[1] == s[3] == 0, s
    with tempfile.TemporaryDirectory() as d:  # guardar y leer el índice da los mismos puntajes
        corpus = os.path.join(d, "c.jsonl.gz")
        open(corpus, "w").close()
        BM25.de_corpus(textos, corpus)
        assert np.allclose(BM25.de_corpus(textos, corpus).puntajes("copper tailings"), s)
        X = np.eye(4, dtype=np.float32)  # el 2 es el único que está en las dos listas tras excluir al 0
        orden = recuperar(X[0], "copper tailings", X, textos, corpus, excluir=0)
        assert 0 not in orden and orden[0] == 2, orden
    assert rrf([[1, 2], [2, 3]])[0] == 2 and rrf([[5], [6, 5]])[0] == 5


def prueba_descarga_reanudable():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.jsonl.gz"
        guardar_pagina(f, ["a\n", "b\n"])
        estado = {"bytes": guardar_pagina(f, ["c\n"])}
        completo = gzip.compress(b"perdida\n")
        with open(f, "ab") as fo:  # corte a mitad de escribir la página siguiente
            fo.write(completo[:len(completo) // 2])
        recortar(f, estado)
        guardar_pagina(f, ["d\n"])
        with gzip.open(f, "rt") as fi:
            assert fi.read() == "a\nb\nc\nd\n"


if __name__ == "__main__":
    pruebas = [f for nombre, f in sorted(globals().items()) if nombre.startswith("prueba_")]
    for f in pruebas:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(pruebas)} pruebas pasaron")
