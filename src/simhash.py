"""SimHash (hiperplanos aleatorios) para búsqueda por similitud coseno.

Un vector v se resume en bits: bit_i = [h_i · v >= 0], con h_i ~ N(0, I).
Dos vectores con ángulo θ difieren en cada bit con probabilidad θ/π, así que la
distancia de Hamming entre firmas estima el ángulo (Charikar, 2002).

Dos formas de usarlo:
  IndiceLSH      L tablas, cada una con una clave de k bits. Candidatos = documentos que
                 caen en el mismo balde que la consulta en alguna tabla; luego se ordenan
                 con el coseno exacto. Con multi-probe (Lv y otros, VLDB 2007) también se
                 revisan los baldes vecinos: los que resultan de cambiar los bits en que la
                 consulta quedó más cerca del hiperplano (|h_i · q| chico), que son los que
                 un vecino cercano tiene más probabilidad de tener distintos.
  FirmasHamming  una firma de B bits por documento (B/8 bytes en vez de 1536). Se recorre
                 la lista por distancia de Hamming (rápido: XOR + popcount) y opcionalmente
                 se reordenan los mejores con el coseno exacto (o con vectores reducidos).

ProyeccionAleatoria reduce la dimensión de los vectores (Johnson-Lindenstrauss) para
guardar una versión más chica con la que reordenar los candidatos.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def _empacar(bits: np.ndarray) -> np.ndarray:
    """(n, B) bool -> (n, ceil(B/64)) uint64."""
    n, B = bits.shape
    pad = (-B) % 64
    if pad:
        bits = np.concatenate([bits, np.zeros((n, pad), dtype=bool)], axis=1)
    by = np.packbits(bits, axis=1, bitorder="little")
    return by.view(np.uint64).reshape(n, -1)


class ProyeccionAleatoria:
    """x -> R^T x / ||R^T x||, con R (dim x d) gaussiana. Conserva los ángulos en promedio."""

    def __init__(self, dim: int, d: int, semilla: int = 1):
        self.R = (np.random.default_rng(semilla + 1000).standard_normal((dim, d)) / np.sqrt(d)).astype(np.float32)
        self.d = d

    def proyectar(self, X: np.ndarray, lote: int = 100000) -> np.ndarray:
        Y = np.concatenate([X[s:s + lote] @ self.R for s in range(0, len(X), lote)])
        Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12
        return Y.astype(np.float32)


class FirmasHamming:
    def __init__(self, dim: int, bits: int, semilla: int = 1):
        self.H = np.random.default_rng(semilla).standard_normal((dim, bits)).astype(np.float32)
        self.bits = bits

    def firmar(self, X: np.ndarray, lote: int = 50000) -> np.ndarray:
        return np.concatenate([_empacar((X[s:s + lote] @ self.H) >= 0) for s in range(0, len(X), lote)])

    def indexar(self, X: np.ndarray):
        self.codigos = self.firmar(X)
        return self

    def hamming(self, q_codigo: np.ndarray) -> np.ndarray:
        return np.bitwise_count(self.codigos ^ q_codigo).sum(axis=1)

    def buscar(self, q: np.ndarray, k: int = 10, reordenar: int = 0, X: np.ndarray | None = None,
               excluir=None, qX: np.ndarray | None = None):
        """Top-k por Hamming; con reordenar=m toma los m mejores y los ordena por X[top] @ qX.

        X puede ser la matriz completa o una versión reducida (entonces qX es la consulta
        reducida); por defecto qX = q.
        """
        d = self.hamming(self.firmar(q[None, :])[0])
        if excluir is not None:
            d[excluir] = np.iinfo(d.dtype).max
        m = min(max(k, reordenar), len(d) - 1)
        top = np.argpartition(d, m)[:m]
        if reordenar and X is not None:
            s = X[top] @ (q if qX is None else qX)
            return top[np.argsort(-s)[:k]]
        return top[np.argsort(d[top], kind="stable")[:k]]

    @property
    def bytes_indice(self) -> int:
        return self.codigos.nbytes


class IndiceLSH:
    def __init__(self, dim: int, k: int, L: int, semilla: int = 1, radio: int = 2):
        rng = np.random.default_rng(semilla)
        self.k, self.L = k, L
        self.H = rng.standard_normal((L, dim, k)).astype(np.float32)
        self.Hq = np.ascontiguousarray(self.H.transpose(1, 0, 2).reshape(dim, L * k))
        self.pot = (1 << np.arange(k, dtype=np.int64))
        # perturbaciones para multi-probe: conjuntos de hasta `radio` bits cambiados
        conj = [()] + [c for r in range(1, radio + 1) for c in combinations(range(k), r)]
        self.cambios = np.zeros((len(conj), k), dtype=np.float32)
        for i, c in enumerate(conj):
            self.cambios[i, list(c)] = 1
        self.mascaras = (self.cambios.astype(np.int64) * self.pot).sum(axis=1)

    def _claves(self, X: np.ndarray, t: int) -> np.ndarray:
        return (((X @ self.H[t]) >= 0).astype(np.int64) * self.pot).sum(axis=1)

    def indexar(self, X: np.ndarray):
        self.tablas = []
        for t in range(self.L):
            c = self._claves(X, t)
            orden = np.argsort(c, kind="stable").astype(np.int32)
            cs = c[orden]
            u, ini = np.unique(cs, return_index=True)
            fin = np.append(ini[1:], len(cs))
            self.tablas.append((u, ini, fin, orden))
        return self

    def claves_sondeo(self, q: np.ndarray, sondeos: int = 1) -> np.ndarray:
        """(L, sondeos) claves a revisar: la propia y las de los bits más dudosos."""
        p = (q @ self.Hq).reshape(self.L, self.k)
        base = ((p >= 0).astype(np.int64) * self.pot).sum(axis=1)
        if sondeos <= 1:
            return base[:, None]
        if sondeos > len(self.mascaras):
            raise ValueError(f"con k={self.k} hay a lo más {len(self.mascaras)} sondeos")
        costo = np.abs(p) @ self.cambios.T                      # (L, perturbaciones)
        elegidos = np.argpartition(costo, sondeos - 1, axis=1)[:, :sondeos]
        return base[:, None] ^ self.mascaras[elegidos]

    def candidatos(self, q: np.ndarray, sondeos: int = 1) -> np.ndarray:
        claves = self.claves_sondeo(q, sondeos)
        partes = []
        for t, (u, ini, fin, orden) in enumerate(self.tablas):
            c = claves[t]
            p = np.searchsorted(u, c)
            ok = p < len(u)
            ok[ok] = u[p[ok]] == c[ok]
            for j in p[ok]:
                partes.append(orden[ini[j]:fin[j]])
        return np.unique(np.concatenate(partes)) if partes else np.zeros(0, dtype=np.int32)

    def buscar(self, q: np.ndarray, X: np.ndarray, k: int = 10, excluir=None, sondeos: int = 1):
        c = self.candidatos(q, sondeos)
        if excluir is not None:
            c = c[c != excluir]
        if len(c) == 0:
            return c, 0
        s = X[c] @ q
        top = np.argsort(-s)[:k]
        return c[top], len(c)

    @property
    def bytes_indice(self) -> int:
        return sum(u.nbytes + ini.nbytes + fin.nbytes + o.nbytes for u, ini, fin, o in self.tablas)
