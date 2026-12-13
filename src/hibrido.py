"""Búsqueda híbrida: por significado (SimHash + coseno) y por palabras (BM25), unidas con RRF."""
from __future__ import annotations

import os
from array import array

import numpy as np
from scipy import sparse

import minhash_lsh as ml
from simhash import FirmasHamming


def firma_corpus(corpus: str, n: int) -> np.ndarray:
    """Tamaño, fecha y documentos del corpus: si cambia, los índices guardados se rehacen."""
    st = os.stat(corpus)
    return np.array([st.st_size, st.st_mtime_ns, n], np.int64)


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
        firma = firma_corpus(corpus, len(textos))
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


def rrf(listas, k: int = 20, pesos=None) -> list[int]:
    """Reciprocal Rank Fusion: ordena por la suma de peso/(k + puesto) en cada lista.

    k=20 y no el 60 habitual: con 60 ganan documentos a media altura en las dos listas por sobre
    los primeros de cada una (ver exp_hibrido.py: recall@10 por título 0,878 contra 0,847, y en el ejemplo del
    eucalipto 4 de 10 resultados con los dos temas contra 2).
    """
    p: dict[int, float] = {}
    for lista, w in zip(listas, pesos or [1] * len(listas)):
        for puesto, j in enumerate(lista, 1):
            p[int(j)] = p.get(int(j), 0) + w / (k + puesto)
    return sorted(p, key=p.get, reverse=True)


def recuperar(q: np.ndarray, consulta: str, X: np.ndarray, textos: list[str], corpus: str,
              modo: str = "hibrido", m: int = 1000, excluir: int | None = None,
              indice: FirmasHamming | None = None, bm25: BM25 | None = None) -> list[int]:
    """Documentos ordenados para la consulta (vector q y texto `consulta`).

    hibrido: RRF (k=20) de los m mejores por significado (SimHash 256 bits + reordenar m con el coseno
    exacto) y los m mejores por BM25; significado o palabras usa sólo una de las listas.
    indice y bm25 ya armados evitan rehacerlos en cada consulta (app.py).
    """
    m = min(m, len(X) - 1)
    listas = []
    if modo != "palabras":
        indice = indice or FirmasHamming(X.shape[1], 256).indexar(X)
        listas.append(indice.buscar(q, m, reordenar=m, X=X))
    if modo != "significado":
        s = (bm25 or BM25.de_corpus(textos, corpus)).puntajes(consulta)
        top = np.argpartition(-s, m)[:m]
        top = top[np.argsort(-s[top], kind="stable")]
        listas.append(top[s[top] > 0])  # sin documentos que no comparten ninguna palabra
    return [j for j in rrf(listas) if j != excluir]
