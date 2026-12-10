"""MinHash + LSH por bandas, implementado con numpy (sin librerías de terceros).

Piezas:
  tokenizar / shingles  -> conjunto de shingles de k palabras (o k caracteres), como enteros en [0, P)
  firmas_minhash        -> matriz (n_docs, n_perm) con h_i(S) = min_{x in S} (a_i x + b_i) mod P
  candidatos_lsh        -> pares (i, j) que comparten al menos una banda completa
  jaccard_exacto        -> |A ∩ B| / |A ∪ B| para verificar candidatos

P = 2^31 - 1 (primo de Mersenne). Con a, x < 2^31 el producto cabe en uint64.
La probabilidad de que dos documentos con similitud s sean candidatos con b bandas
de r filas es 1 - (1 - s^r)^b.
"""
from __future__ import annotations

import re
import time
import zlib
from dataclasses import dataclass

import numpy as np

P = np.uint64((1 << 31) - 1)
# Los shingles son < P < 2^31: se guardan como uint32 (la mitad de memoria que uint64).
SH = np.uint32
_TOKEN = re.compile(r"[a-z0-9]+")
# multiplicadores impares fijos para combinar k palabras en un shingle
_MULT = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
                  0x27D4EB2F165667C5, 0xFF51AFD7ED558CCD], dtype=np.uint64)


def tokenizar(texto: str) -> list[str]:
    return _TOKEN.findall(texto.lower())


def shingles_caracteres(texto: str, k: int = 5) -> np.ndarray:
    """Shingles de k caracteres consecutivos, hasheados a [0, P), únicos y ordenados.

    El texto se normaliza igual que para las palabras (minúsculas, sólo [a-z0-9], un espacio
    entre palabras), así que los k-gramas cruzan los límites entre palabras.
    """
    b = np.frombuffer(" ".join(tokenizar(texto)).encode("ascii"), dtype=np.uint8).astype(np.uint64)
    if len(b) == 0:
        return np.zeros(1, dtype=SH)
    if len(b) < k:
        k = len(b)
    m = len(b) - k + 1
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(k):  # con k <= 8 esto es exacto: k bytes caben en 64 bits
            h = (h << np.uint64(8)) ^ (h >> np.uint64(56)) ^ b[j:j + m]
        h *= _MULT[0]       # mezcla los bits antes de reducir módulo P
        h ^= h >> np.uint64(29)
    return np.unique(h % P).astype(SH)


def shingles(texto: str, k: int = 3, tipo: str = "palabras") -> np.ndarray:
    """Shingles de k palabras consecutivas, hasheados a [0, P), únicos y ordenados.

    Con tipo="caracteres" usa k caracteres en vez de k palabras.
    """
    if tipo == "caracteres":
        return shingles_caracteres(texto, k)
    if tipo != "palabras":
        raise ValueError(tipo)
    tok = tokenizar(texto)
    if not tok:
        return np.zeros(1, dtype=SH)
    ids = np.fromiter((zlib.crc32(t.encode()) for t in tok), dtype=np.uint64, count=len(tok))
    if len(ids) < k:  # texto muy corto: se usa como un único shingle
        k = len(ids)
    m = len(ids) - k + 1
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(k):
            h ^= ids[j:j + m] * _MULT[j]
            h = (h << np.uint64(13)) | (h >> np.uint64(51))
    return np.unique(h % P).astype(SH)


def shingles_lote(textos, k: int = 3, tipo: str = "palabras") -> list[np.ndarray]:
    return [shingles(t, k, tipo) for t in textos]


@dataclass
class MinHasher:
    n_perm: int = 128
    semilla: int = 1

    def __post_init__(self):
        rng = np.random.default_rng(self.semilla)
        self.a = rng.integers(1, int(P), self.n_perm, dtype=np.uint64)
        self.b = rng.integers(0, int(P), self.n_perm, dtype=np.uint64)

    def firmas(self, conjuntos: list[np.ndarray], lote: int = 20000) -> np.ndarray:
        """Firmas MinHash de todos los conjuntos. Procesa por lotes con reduceat."""
        n = len(conjuntos)
        out = np.empty((n, self.n_perm), dtype=np.uint32)
        for c0 in range(0, n, lote):
            parte = conjuntos[c0:c0 + lote]
            largos = np.fromiter((len(s) for s in parte), dtype=np.int64, count=len(parte))
            inicios = np.concatenate(([0], np.cumsum(largos)[:-1]))
            x = np.concatenate(parte).astype(np.uint64)
            for i in range(self.n_perm):
                h = (self.a[i] * x + self.b[i]) % P
                out[c0:c0 + len(parte), i] = np.minimum.reduceat(h, inicios)
        return out


def jaccard_estimado(sig: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Fracción de posiciones en que coinciden las firmas (estimador insesgado de Jaccard)."""
    return (sig[i] == sig[j]).mean(axis=1)


def candidatos_lsh(sig: np.ndarray, b: int, r: int, max_balde: int = 2000, semilla: int = 7):
    """Pares candidatos (i < j) que coinciden en al menos una banda de r filas.

    Devuelve (i, j, info), con info = {'baldes_grandes': ..., 'pares_brutos': ...}.
    Los baldes con más de max_balde documentos se ignoran (texto repetido, p. ej. avisos de
    copyright) y se informan aparte.
    """
    n, k = sig.shape
    assert b * r <= k, f"b*r = {b * r} > {k} permutaciones"
    rng = np.random.default_rng(semilla)
    mult = rng.integers(1, 2 ** 63, size=r, dtype=np.uint64) | np.uint64(1)
    claves_pares = []
    grandes = 0
    brutos = 0
    for banda in range(b):
        bloque = sig[:, banda * r:(banda + 1) * r].astype(np.uint64)
        with np.errstate(over="ignore"):
            clave = (bloque * mult).sum(axis=1, dtype=np.uint64)
        orden = np.argsort(clave, kind="stable")
        cs = clave[orden]
        corte = np.flatnonzero(np.diff(cs)) + 1
        ini = np.concatenate(([0], corte))
        fin = np.concatenate((corte, [n]))
        tam = fin - ini
        # baldes de tamaño 2 (la gran mayoría): vectorizado
        d2 = ini[tam == 2]
        if len(d2):
            a_, b_ = orden[d2], orden[d2 + 1]
            claves_pares.append(np.minimum(a_, b_).astype(np.int64) * n + np.maximum(a_, b_))
            brutos += len(d2)
        # baldes más grandes: todos los pares dentro del balde
        for s, e in zip(ini[(tam > 2) & (tam <= max_balde)], fin[(tam > 2) & (tam <= max_balde)]):
            idx = np.sort(orden[s:e]).astype(np.int64)
            ii, jj = np.triu_indices(len(idx), 1)
            claves_pares.append(idx[ii] * n + idx[jj])
            brutos += len(ii)
        grandes += int((tam > max_balde).sum())
    if claves_pares:
        u = np.unique(np.concatenate(claves_pares))
    else:
        u = np.zeros(0, dtype=np.int64)
    return u // n, u % n, {"baldes_grandes": grandes, "pares_brutos": brutos}


def jaccard_exacto(conjuntos: list[np.ndarray], i: np.ndarray, j: np.ndarray) -> np.ndarray:
    out = np.empty(len(i), dtype=np.float64)
    for t, (a, b) in enumerate(zip(i, j)):
        A, B = conjuntos[a], conjuntos[b]
        inter = len(np.intersect1d(A, B, assume_unique=True))
        out[t] = inter / (len(A) + len(B) - inter)
    return out


def prob_candidato(s, b: int, r: int):
    """Curva S teórica."""
    s = np.asarray(s, dtype=float)
    return 1 - (1 - s ** r) ** b


def umbral_aprox(b: int, r: int) -> float:
    """Similitud donde la curva S sube más rápido: (1/b)^(1/r)."""
    return (1 / b) ** (1 / r)


class Cronometro:
    def __init__(self):
        self.t = {}

    def __call__(self, nombre):
        crono = self

        class _C:
            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, *exc):
                crono.t[nombre] = crono.t.get(nombre, 0) + time.perf_counter() - self.t0

        return _C()
