"""LSHBloom: LSH por bandas con un filtro de Bloom por banda, en vez de tablas (Khan y otros, PVLDB 2025).

Los documentos llegan en orden. Para cada uno:
  1. se calcula la clave de cada una de sus b bandas (las mismas de minhash_lsh.candidatos_lsh);
  2. si alguna clave ya está en el filtro de su banda, el documento se marca como duplicado
     de alguno anterior;
  3. se insertan sus b claves en los filtros.

No se guardan los documentos ni sus firmas, sólo los b filtros. A cambio no se sabe con
qué documento coincide (no se puede verificar con Jaccard exacto) y el filtro agrega falsos
positivos: un documento nuevo se marca por error con probabilidad ~ 1 - (1 - p_banda)^b.

Todo está vectorizado por lotes. Dentro de un lote se respetan el orden y los duplicados
entre documentos del mismo lote, así que el resultado es el mismo que procesar de a uno.
"""
from __future__ import annotations

import math
import time

import numpy as np

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def _mezclar(x: np.ndarray) -> np.ndarray:
    """splitmix64: convierte una clave en 64 bits bien repartidos."""
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * _M1
        x = (x ^ (x >> np.uint64(27))) * _M2
        return x ^ (x >> np.uint64(31))


def tamano_optimo(n: int, p: float) -> tuple[int, int]:
    """Bits m y número de funciones k para n elementos con tasa de falsos positivos p."""
    m = max(64, math.ceil(-n * math.log(p) / math.log(2) ** 2))
    k = max(1, round(m / n * math.log(2)))
    return m, k


class FiltroBloom:
    """Filtro de Bloom de m bits con k funciones (doble hashing de Kirsch y Mitzenmacher)."""

    def __init__(self, m: int, k: int):
        self.m, self.k = int(m), int(k)
        self.bits = np.zeros((self.m + 7) // 8, dtype=np.uint8)

    def _posiciones(self, claves: np.ndarray) -> np.ndarray:
        h1 = _mezclar(claves)
        h2 = _mezclar(claves ^ np.uint64(0x5851F42D4C957F2D)) | np.uint64(1)
        i = np.arange(self.k, dtype=np.uint64)
        with np.errstate(over="ignore"):
            return (h1[:, None] + i[None, :] * h2[:, None]) % np.uint64(self.m)  # (len(claves), k)

    def contiene(self, claves: np.ndarray) -> np.ndarray:
        pos = self._posiciones(claves)
        presentes = (self.bits[pos >> np.uint64(3)] >> (pos & np.uint64(7)).astype(np.uint8)) & 1
        return presentes.all(axis=1)

    def agregar(self, claves: np.ndarray) -> None:
        pos = self._posiciones(claves).ravel()
        np.bitwise_or.at(self.bits, pos >> np.uint64(3), (1 << (pos & np.uint64(7))).astype(np.uint8))

    @property
    def nbytes(self) -> int:
        return self.bits.nbytes


def claves_bandas(sig: np.ndarray, b: int, r: int, semilla: int = 7) -> np.ndarray:
    """Clave de cada banda de cada documento, (n, b) uint64. Igual que en minhash_lsh.candidatos_lsh."""
    n, k = sig.shape
    assert b * r <= k, f"b*r = {b * r} > {k} permutaciones"
    rng = np.random.default_rng(semilla)
    mult = rng.integers(1, 2 ** 63, size=r, dtype=np.uint64) | np.uint64(1)
    out = np.empty((n, b), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for banda in range(b):
            out[:, banda] = (sig[:, banda * r:(banda + 1) * r].astype(np.uint64) * mult).sum(axis=1, dtype=np.uint64)
    return out


def _repetidos_en_lote(col: np.ndarray) -> np.ndarray:
    """True en las filas cuya clave ya apareció en una fila anterior del mismo lote."""
    orden = np.argsort(col, kind="stable")
    cs = col[orden]
    rep = np.zeros(len(col), dtype=bool)
    rep[orden[1:]] = cs[1:] == cs[:-1]
    return rep


def falsos_positivos_esperados(n: int, b: int, m: int, k: int, sin_duplicado: np.ndarray,
                               lote: int = 10000) -> float:
    """Cuántos documentos sin duplicado se marcarían por error, recorriendo en orden.

    Cuando llega el documento t, cada filtro tiene ~t claves, así que su tasa de falsos
    positivos es (1 - e^(-k t / m))^k, mucho menor que la de diseño hasta que se llena.
    Con lotes, el documento t se consulta contra el filtro como estaba al inicio de su lote
    (los repetidos dentro del lote se comparan en forma exacta).
    """
    t = (np.flatnonzero(sin_duplicado) // lote * lote).astype(float)
    fp_banda = (1 - np.exp(-k * t / m)) ** k
    return float((1 - (1 - fp_banda) ** b).sum())


def dedup_bloom(claves: np.ndarray, p_doc: float, lote: int = 10000):
    """Recorre los documentos en orden con un filtro de Bloom por banda.

    p_doc es la probabilidad de marcar por error un documento sin duplicados cuando los
    filtros ya están llenos (el último documento); cada filtro se dimensiona para n claves
    con p_banda = 1 - (1 - p_doc)^(1/b). Antes de llenarse la tasa es menor (ver
    falsos_positivos_esperados). Devuelve (marcado: bool[n], info).
    """
    n, b = claves.shape
    p_banda = 1 - (1 - p_doc) ** (1 / b)
    m, k = tamano_optimo(n, p_banda)
    filtros = [FiltroBloom(m, k) for _ in range(b)]
    marcado = np.zeros(n, dtype=bool)
    t0 = time.perf_counter()
    for s in range(0, n, lote):
        bloque = claves[s:s + lote]
        for j, f in enumerate(filtros):
            col = bloque[:, j]
            marcado[s:s + len(bloque)] |= f.contiene(col) | _repetidos_en_lote(col)
            f.agregar(col)
    return marcado, {"p_doc": p_doc, "p_banda": p_banda, "m": m, "bits_por_clave": m / n, "k": k,
                     "memoria_MB": sum(f.nbytes for f in filtros) / 2**20,
                     "t_s": time.perf_counter() - t0}


def dedup_tabla(claves: np.ndarray, lote: int = 10000):
    """Lo mismo, pero con un conjunto exacto de claves por banda (LSH con tablas, sin verificar).

    La memoria informada es la mínima de una tabla: 8 bytes por clave distinta, más 4 bytes por
    documento y banda si además se guarda qué documento tiene cada clave (lo que hace falta
    para verificar con Jaccard exacto).
    """
    n, b = claves.shape
    vistas = [np.zeros(0, dtype=np.uint64) for _ in range(b)]
    marcado = np.zeros(n, dtype=bool)
    t0 = time.perf_counter()
    for s in range(0, n, lote):
        bloque = claves[s:s + lote]
        for j in range(b):
            col = bloque[:, j]
            v = vistas[j]
            i = np.searchsorted(v, col)
            esta = (i < len(v)) & (v[np.minimum(i, len(v) - 1)] == col) if len(v) else np.zeros(len(col), bool)
            marcado[s:s + len(bloque)] |= esta | _repetidos_en_lote(col)
            vistas[j] = np.union1d(v, col)
    distintas = sum(len(v) for v in vistas)
    return marcado, {"memoria_claves_MB": distintas * 8 / 2**20,
                     "memoria_con_ids_MB": (distintas * 8 + n * b * 4) / 2**20,
                     "t_s": time.perf_counter() - t0}
