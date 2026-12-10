"""Búsqueda por significado: exacta (fuerza bruta) vs. SimHash.

    python src/exp_busqueda.py                  # = base: 1000 consultas sobre todo el corpus
    python src/exp_busqueda.py base --consultas 300
    python src/exp_busqueda.py multiprobe       # LSH con tablas, con y sin multi-probe (k, L, sondeos)
    python src/exp_busqueda.py proyecciones     # reordenar con vectores reducidos (proyección aleatoria / PCA)
    python src/exp_busqueda.py escala --emb data/procesado/embeddings_ampliado.npy --replicas 3

Cada consulta es un resumen del corpus (se excluye a sí mismo de los resultados). La
respuesta "verdadera" son sus 10 vecinos más cercanos por coseno exacto.

recall@10 cuenta como acierto todo resultado con coseno >= al del 10.º vecino exacto: hay
resúmenes idénticos, y si el 10.º empata con el 11.º, cualquiera de los dos es correcto.
recall@10_estricto compara contra un top-10 fijo (el que elige argpartition).

Métricas: recall@10, tiempo por consulta, memoria del índice y tiempo de construcción.
La memoria incluye los vectores float32 cuando el método los necesita para reordenar.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from simhash import FirmasHamming, IndiceLSH, ProyeccionAleatoria

RES = Path("resultados/busqueda")  # se cambian con --res y --fig
FIG = Path("figuras")
TOL = 1e-6
MB = 2 ** 20


# ------------------------------------------------------------------ utilidades
def verdad_exacta(X, Q, k, lote=64):
    """Para cada consulta: ids del top-k exacto (sin ella misma) y coseno del k-ésimo."""
    ids, tau = np.zeros((len(Q), k), dtype=np.int64), np.zeros(len(Q), dtype=np.float32)
    for s in range(0, len(Q), lote):
        qs = Q[s:s + lote]
        S = X @ X[qs].T
        S[qs, np.arange(len(qs))] = -np.inf
        top = np.argpartition(-S, k - 1, axis=0)[:k]
        ids[s:s + len(qs)] = top.T
        tau[s:s + len(qs)] = S[top, np.arange(len(qs))].min(axis=0)
    return ids, tau


class Evaluador:
    def __init__(self, X, Q, k):
        self.X, self.Q, self.k = X, Q, k
        self.ids, self.tau = verdad_exacta(X, Q, k)
        self.sets = [set(r.tolist()) for r in self.ids]

    def recall(self, j, res):
        """(recall con empates, recall estricto) de la consulta j-ésima."""
        res = np.asarray(res, dtype=np.int64)
        if len(res) == 0:
            return 0.0, 0.0
        s = self.X[res] @ self.X[self.Q[j]]
        return (min(int((s >= self.tau[j] - TOL).sum()), self.k) / self.k,
                len(set(res.tolist()) & self.sets[j]) / self.k)

    def medir(self, f):
        """f(j, q) -> (resultados, candidatos). Devuelve recall, recall estricto, ms, candidatos."""
        rs, re, ts, cs = [], [], [], []
        for j, q in enumerate(self.Q):
            t1 = time.perf_counter()
            r, nc = f(j, q)
            ts.append(time.perf_counter() - t1)
            a, b = self.recall(j, r)
            rs.append(a); re.append(b); cs.append(nc)
        return {"recall@10": float(np.mean(rs)), "recall@10_estricto": float(np.mean(re)),
                "ms_por_consulta": float(np.mean(ts)) * 1e3, "candidatos_prom": float(np.mean(cs))}


def tiempo_exacto(X, Q, k, max_consultas=1000):
    t0 = time.perf_counter()
    for q in Q[:max_consultas]:
        s = X @ X[q]
        s[q] = -np.inf
        np.argpartition(-s, k)[:k]
    return (time.perf_counter() - t0) / min(len(Q), max_consultas)


def cargar(a):
    X = np.load(a.emb).astype(np.float32)
    rng = np.random.default_rng(a.semilla)
    Q = rng.choice(len(X), a.consultas, replace=False)
    print(f"{len(X)} documentos de {X.shape[1]} dimensiones; {len(Q)} consultas", flush=True)
    return X, Q


def guardar(df, nombre, meta):
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / f"{nombre}.csv", index=False)
    (RES / f"{nombre}_meta.json").write_text(json.dumps(meta, indent=2))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    return plt


def _miles(n):
    return f"{n:,}".replace(",", ".")


# ------------------------------------------------------------------ base
def exp_base(a):
    X, Q = cargar(a)
    n, dim = X.shape
    k = a.k
    ev = Evaluador(X, Q, k)
    MBX = X.nbytes / MB
    t_ex = tiempo_exacto(X, Q, k)
    filas = [{"metodo": "Exacto (fuerza bruta)", "param": "-", "recall@10": 1.0, "recall@10_estricto": 1.0,
              "ms_por_consulta": t_ex * 1e3, "MB_indice": MBX, "s_construccion": 0.0, "candidatos_prom": n - 1}]
    print(f"exacto: {t_ex * 1e3:.2f} ms/consulta, {MBX:.0f} MB")

    for bits in [64, 128, 256, 512]:
        t0 = time.perf_counter(); F = FirmasHamming(dim, bits, a.semilla).indexar(X); tc = time.perf_counter() - t0
        for reord in [0, 100, 1000]:
            m = ev.medir(lambda j, q: (F.buscar(X[q], k, reordenar=reord, X=X, excluir=q), max(reord, k)))
            nombre = "SimHash + Hamming" + (f" + reordenar {reord}" if reord else "")
            filas.append({"metodo": nombre, "param": f"{bits} bits", "bits": bits, "reordenar": reord, **m,
                          "MB_indice": F.bytes_indice / MB + (MBX if reord else 0),
                          "MB_firmas": F.bytes_indice / MB, "s_construccion": tc})
            print(f"  {nombre:36s} {bits:4d} bits: recall@10={m['recall@10']:.3f} "
                  f"(estricto {m['recall@10_estricto']:.3f})  {m['ms_por_consulta']:.2f} ms", flush=True)

    for kb in [10, 14, 18]:
        for L in [4, 8, 16, 32]:
            t0 = time.perf_counter(); I = IndiceLSH(dim, kb, L, a.semilla).indexar(X); tc = time.perf_counter() - t0
            m = ev.medir(lambda j, q: I.buscar(X[q], X, k, excluir=q))
            filas.append({"metodo": "SimHash LSH (tablas)", "param": f"k={kb}, L={L}", "k_bits": kb, "L": L, **m,
                          "MB_indice": I.bytes_indice / MB + MBX, "MB_tablas": I.bytes_indice / MB,
                          "s_construccion": tc})
            print(f"  LSH k={kb:2d} L={L:2d}: recall@10={m['recall@10']:.3f}  {m['ms_por_consulta']:.2f} ms  "
                  f"candidatos={m['candidatos_prom']:.0f} ({m['candidatos_prom'] / n:.2%})", flush=True)

    df = pd.DataFrame(filas)
    guardar(df, "busqueda", {"n": n, "dim": dim, "consultas": len(Q), "k": k, "emb": a.emb})
    figuras_base(df, n)


def figuras_base(df, n):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ex = df[df.metodo.str.startswith("Exacto")].iloc[0]
    ax.plot(ex["ms_por_consulta"], 1.0, "k*", ms=12, label="Exacto (fuerza bruta)")
    for kb, mk in zip([10, 14, 18], ["o", "s", "^"]):
        g = df[(df.metodo == "SimHash LSH (tablas)") & (df.k_bits == kb)]
        ax.plot(g.ms_por_consulta, g["recall@10"], mk + "-", label=f"LSH tablas, k={kb} (L=4..32)")
    for reord, mk in [(0, "x"), (100, "D"), (1000, "P")]:
        g = df[(df.metodo.str.startswith("SimHash + Hamming")) & (df.reordenar == reord)]
        ax.plot(g.ms_por_consulta, g["recall@10"], mk + ":", label=f"Hamming{' + reordenar ' + str(reord) if reord else ''} (64..512 bits)")
    ax.set_xscale("log"); ax.set_xlabel("Tiempo por consulta [ms]"); ax.set_ylabel("Recall@10")
    ax.set_title(f"Búsqueda por significado, {_miles(n)} resúmenes")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(FIG / "busqueda_recall_tiempo.png", dpi=160)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    g = df[(df.metodo == "SimHash + Hamming + reordenar 1000")]
    ax.bar([f"{int(b)} bits" for b in g.bits], g.MB_firmas, color="C2", label="Firmas SimHash")
    ax.axhline(ex["MB_indice"], color="k", ls="--", label=f"Vectores float32: {ex['MB_indice']:.0f} MB")
    for x, (mb, rc) in enumerate(zip(g.MB_firmas, g["recall@10"])):
        ax.text(x, mb, f"{mb:.1f} MB\nrecall@10 {rc:.2f}*", ha="center", va="bottom", fontsize=8)
    ax.text(0.99, 0.6, "* reordenando los 1.000 mejores con el vector exacto", transform=ax.transAxes, ha="right", fontsize=7)
    ax.set_ylabel("Memoria [MB]"); ax.set_title("Memoria del índice: firmas vs. vectores")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3); fig.tight_layout()
    fig.savefig(FIG / "busqueda_memoria.png", dpi=160)
    plt.close("all")


# ------------------------------------------------------------------ multi-probe
def exp_multiprobe(a):
    X, Q = cargar(a)
    n, dim = X.shape
    k = a.k
    ev = Evaluador(X, Q, k)
    MBX = X.nbytes / MB
    filas = []
    for kb in [10, 12, 14, 16, 18]:
        for L in [4, 8, 16, 32]:
            t0 = time.perf_counter(); I = IndiceLSH(dim, kb, L, a.semilla).indexar(X); tc = time.perf_counter() - t0
            for T in [1, 4, 16, 50]:
                if T > len(I.mascaras):
                    continue
                m = ev.medir(lambda j, q: I.buscar(X[q], X, k, excluir=q, sondeos=T))
                filas.append({"k_bits": kb, "L": L, "sondeos": T, **m, "fraccion_revisada": m["candidatos_prom"] / n,
                              "MB_tablas": I.bytes_indice / MB, "MB_indice": I.bytes_indice / MB + MBX,
                              "s_construccion": tc})
                print(f"  k={kb:2d} L={L:2d} sondeos={T:2d}: recall@10={m['recall@10']:.3f}  "
                      f"{m['ms_por_consulta']:6.2f} ms  revisa {m['candidatos_prom'] / n:6.2%}", flush=True)
    df = pd.DataFrame(filas)
    guardar(df, "multiprobe", {"n": n, "dim": dim, "consultas": len(Q), "k": k, "emb": a.emb,
                               "radio": 2, "nota": "sondeos=1 es el LSH con tablas sin multi-probe"})
    figura_multiprobe(df, n)


def _frontera(g, x, y):
    """Puntos no dominados (menor x, mayor y)."""
    g = g.sort_values(x)
    mejor, filas = -1.0, []
    for _, r in g.iterrows():
        if r[y] > mejor:
            filas.append(r); mejor = r[y]
    return pd.DataFrame(filas)


def figura_multiprobe(df, n):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, x, xl in [(axs[0], "fraccion_revisada", "Fracción del corpus revisada"),
                      (axs[1], "ms_por_consulta", "Tiempo por consulta [ms]")]:
        for T, c in zip([1, 4, 16, 50], ["C0", "C1", "C2", "C3"]):
            g = df[df.sondeos == T]
            if g.empty:
                continue
            lab = "sin multi-probe" if T == 1 else f"{T} baldes por tabla"
            ax.scatter(g[x], g["recall@10"], s=12, color=c, alpha=.35)
            fr = _frontera(g, x, "recall@10")
            ax.plot(fr[x], fr["recall@10"], "-o", ms=3, color=c, label=lab)
        ax.set_xscale("log"); ax.set_xlabel(xl); ax.set_ylabel("Recall@10"); ax.grid(alpha=.3, which="both")
    axs[0].legend(fontsize=8, title="Línea: mejores configuraciones\n(k = 10..18 bits, L = 4..32)", title_fontsize=7)
    fig.suptitle(f"LSH con tablas y multi-probe, {_miles(n)} resúmenes")
    fig.tight_layout(); fig.savefig(FIG / "busqueda_multiprobe.png", dpi=160); plt.close("all")


# ------------------------------------------------------------------ proyecciones
def pca(X, d):
    """Base (dim x d) de los d ejes principales sin centrar: aproxima mejor los productos punto."""
    C = (X.T @ X) / len(X)
    w, V = np.linalg.eigh(C.astype(np.float64))
    return V[:, ::-1][:, :d].astype(np.float32), float(w[::-1][:d].sum() / w.sum())


def exp_proyecciones(a):
    X, Q = cargar(a)
    n, dim = X.shape
    k = a.k
    ev = Evaluador(X, Q, k)
    MBX = X.nbytes / MB
    firmas = {b: FirmasHamming(dim, b, a.semilla).indexar(X) for b in [256, 512]}
    filas = []
    for b, F in firmas.items():
        m = ev.medir(lambda j, q: (F.buscar(X[q], k, reordenar=1000, X=X, excluir=q), 1000))
        filas.append({"reduccion": "ninguna (384 dims)", "d": dim, "bits": b, "etapa": "Hamming + reordenar 1000", **m,
                      "MB_vectores": MBX, "MB_firmas": F.bytes_indice / MB, "MB_indice": MBX + F.bytes_indice / MB})
        print(f"  {b} bits + reordenar con 384 dims: recall@10={m['recall@10']:.3f}", flush=True)

    for metodo in ["proyección aleatoria", "PCA"]:
        for d in [32, 64, 96, 128, 192]:
            t0 = time.perf_counter()
            if metodo == "PCA":
                W, var = pca(X, d)
                Y = (X @ W).astype(np.float32)
            else:
                P = ProyeccionAleatoria(dim, d, a.semilla)
                Y, var = P.proyectar(X), float("nan")
            tc = time.perf_counter() - t0
            MBY = Y.nbytes / MB
            # (1) búsqueda exacta en el espacio reducido, sin firmas
            def exacta_red(j, q):
                s = Y @ Y[q]; s[q] = -np.inf
                return np.argpartition(-s, k)[:k], n - 1
            m = ev.medir(exacta_red)
            filas.append({"reduccion": metodo, "d": d, "bits": 0, "etapa": "fuerza bruta en dims reducidas", **m,
                          "MB_vectores": MBY, "MB_firmas": 0.0, "MB_indice": MBY, "s_construccion": tc,
                          "varianza_explicada": var})
            print(f"  {metodo} d={d:3d}: exacto reducido recall@10={m['recall@10']:.3f}  {MBY:.0f} MB", flush=True)
            # (2) firmas + reordenar 1000 con los vectores reducidos
            for b, F in firmas.items():
                m = ev.medir(lambda j, q: (F.buscar(X[q], k, reordenar=1000, X=Y, excluir=q, qX=Y[q]), 1000))
                filas.append({"reduccion": metodo, "d": d, "bits": b, "etapa": "Hamming + reordenar 1000", **m,
                              "MB_vectores": MBY, "MB_firmas": F.bytes_indice / MB,
                              "MB_indice": MBY + F.bytes_indice / MB, "s_construccion": tc,
                              "varianza_explicada": var})
                print(f"      {b} bits + reordenar con {d} dims: recall@10={m['recall@10']:.3f}  "
                      f"{m['ms_por_consulta']:.2f} ms  {MBY + F.bytes_indice / MB:.0f} MB", flush=True)
    df = pd.DataFrame(filas)
    guardar(df, "proyecciones", {"n": n, "dim": dim, "consultas": len(Q), "k": k, "emb": a.emb,
                                 "nota": "PCA sin centrar ajustada sobre todo el corpus; proyección aleatoria gaussiana normalizada"})
    figura_proyecciones(df, n, MBX)


def figura_proyecciones(df, n, MBX):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    estilos = {("proyección aleatoria", 256): ("C0", "-o"), ("proyección aleatoria", 512): ("C0", "--s"),
               ("PCA", 256): ("C1", "-o"), ("PCA", 512): ("C1", "--s")}
    for (met, b), (c, st) in estilos.items():
        g = df[(df.reduccion == met) & (df.bits == b)].sort_values("d")
        ax.plot(g.MB_indice, g["recall@10"], st, color=c, ms=4, label=f"{b} bits + reordenar con {met}")
        for _, r in g.iterrows():
            ax.annotate(f"{int(r.d)}", (r.MB_indice, r["recall@10"]), fontsize=6, xytext=(2, -8), textcoords="offset points")
    for met, c in [("proyección aleatoria", "C0"), ("PCA", "C1")]:
        g = df[(df.reduccion == met) & (df.bits == 0)].sort_values("d")
        ax.plot(g.MB_indice, g["recall@10"], ":", color=c, alpha=.6, label=f"fuerza bruta con {met}")
    ref = df[df.reduccion.str.startswith("ninguna")]
    for i, (_, r) in enumerate(ref.iterrows()):
        ax.plot(r.MB_indice, r["recall@10"], "k*", ms=9)
        ax.annotate(f"{int(r.bits)} bits + 384 dims", (r.MB_indice, r["recall@10"]), fontsize=7, ha="right",
                    va="center", xytext=(-8, 0), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("Memoria del índice [MB] (firmas + vectores para reordenar)")
    ax.set_ylabel("Recall@10"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"Reordenar con vectores reducidos, {_miles(n)} resúmenes\n(número = dimensiones)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "busqueda_proyecciones.png", dpi=160); plt.close("all")


# ------------------------------------------------------------------ escala
def rotar_copias(X, replicas, semilla):
    """X seguido de `replicas` copias rotadas al azar: cada copia conserva sus ángulos
    internos y queda casi ortogonal al resto (sirve para tiempo y memoria, no para calidad)."""
    rng = np.random.default_rng(semilla + 77)
    partes = [X]
    for _ in range(replicas):
        R, _ = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
        partes.append((X @ R.astype(np.float32)).astype(np.float32))
    return np.concatenate(partes)


def exp_escala(a):
    X0 = np.load(a.emb).astype(np.float32)
    n_real, dim = X0.shape
    Xg = rotar_copias(X0, a.replicas, a.semilla)
    del X0
    tamanos = sorted({t for t in a.tamanos if t <= len(Xg)})
    print(f"{n_real} documentos reales + {a.replicas} copias rotadas = {len(Xg)}; tamaños {tamanos}", flush=True)
    k, filas = a.k, []
    for n in tamanos:
        X = Xg[:n]
        rng = np.random.default_rng(a.semilla)
        Q = rng.choice(min(n, n_real), a.consultas, replace=False)
        ev = Evaluador(X, Q, k)
        MBX = X.nbytes / MB
        base = {"n": n, "copias": n > n_real}
        t_ex = tiempo_exacto(X, Q, k, 300)
        filas.append({**base, "metodo": "Exacto (fuerza bruta)", "recall@10": 1.0, "ms_por_consulta": t_ex * 1e3,
                      "MB_indice": MBX, "s_construccion": 0.0})
        print(f"n={n}: exacto {t_ex * 1e3:.1f} ms", flush=True)

        for b in [256, 512]:
            t0 = time.perf_counter(); F = FirmasHamming(dim, b, a.semilla).indexar(X); tc = time.perf_counter() - t0
            m = ev.medir(lambda j, q: (F.buscar(X[q], k, reordenar=1000, X=X, excluir=q), 1000))
            filas.append({**base, "metodo": f"SimHash {b} bits + reordenar 1000", **m,
                          "MB_indice": MBX + F.bytes_indice / MB, "MB_firmas": F.bytes_indice / MB, "s_construccion": tc})
            print(f"  {filas[-1]['metodo']}: recall@10={m['recall@10']:.3f} {m['ms_por_consulta']:.1f} ms", flush=True)
            if a.d_red and b == a.bits_red:
                t0 = time.perf_counter()
                P = ProyeccionAleatoria(dim, a.d_red, a.semilla); Y = P.proyectar(X)
                tcy = time.perf_counter() - t0
                m = ev.medir(lambda j, q: (F.buscar(X[q], k, reordenar=1000, X=Y, excluir=q, qX=Y[q]), 1000))
                filas.append({**base, "metodo": f"SimHash {b} bits + reordenar 1000 con {a.d_red} dims (proy. aleatoria)", **m,
                              "MB_indice": Y.nbytes / MB + F.bytes_indice / MB, "MB_firmas": F.bytes_indice / MB,
                              "s_construccion": tc + tcy})
                print(f"  {filas[-1]['metodo']}: recall@10={m['recall@10']:.3f} {m['ms_por_consulta']:.1f} ms", flush=True)
                del Y

        t0 = time.perf_counter(); I = IndiceLSH(dim, a.lsh_k, a.lsh_L, a.semilla).indexar(X); tc = time.perf_counter() - t0
        for T in sorted({1, a.sondeos}):
            m = ev.medir(lambda j, q: I.buscar(X[q], X, k, excluir=q, sondeos=T))
            nom = f"LSH tablas k={a.lsh_k}, L={a.lsh_L}" + (f", multi-probe {T}" if T > 1 else "")
            filas.append({**base, "metodo": nom, **m, "fraccion_revisada": m["candidatos_prom"] / n,
                          "MB_indice": MBX + I.bytes_indice / MB, "MB_tablas": I.bytes_indice / MB, "s_construccion": tc})
            print(f"  {nom}: recall@10={m['recall@10']:.3f} {m['ms_por_consulta']:.1f} ms "
                  f"revisa {m['candidatos_prom'] / n:.2%}", flush=True)
        del I
    df = pd.DataFrame(filas)
    guardar(df, "escala", {"n_real": n_real, "replicas": a.replicas, "dim": dim, "consultas": a.consultas, "k": k,
                           "emb": a.emb, "nota": "sobre n_real son copias rotadas al azar: sirven para tiempo y memoria"})
    figura_escala(df, n_real)


def figura_escala(df, n_real):
    plt = _plt()
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    def etiqueta(x, _):
        return f"{x / 1e6:g} M" if x >= 1e6 else f"{x / 1e3:.0f} mil"
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    lineas = []
    for i, (met, g) in enumerate(df.groupby("metodo", sort=False)):
        st = "k*-" if met.startswith("Exacto") else f"C{i}o-"
        lineas += axs[0].plot(g.n, g.ms_por_consulta, st, ms=5, label=met)
        axs[1].plot(g.n, g["recall@10"], st, ms=5)
        # memoria propia de cada estructura; los vectores (que todos usan para reordenar) van en negro
        col = "MB_firmas" if "SimHash" in met else ("MB_tablas" if "LSH" in met else "MB_indice")
        if "multi-probe" not in met:
            axs[2].plot(g.n, g[col], st, ms=5)
    ns = sorted(df.n.unique())
    axs[2].set_title("Firmas o tablas; en negro, los vectores float32\n(los métodos aproximados también los usan para reordenar)", fontsize=8)
    for ax, yl in zip(axs, ["Tiempo por consulta [ms]", "Recall@10", "Memoria [MB]"]):
        ax.set_xscale("log"); ax.set_xlabel("Documentos"); ax.set_ylabel(yl); ax.grid(alpha=.3, which="both")
        ax.xaxis.set_major_locator(FixedLocator(ns)); ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(etiqueta)); ax.tick_params(axis="x", labelsize=7, rotation=45)
        ax.axvline(n_real, color="gray", ls=":", lw=1)
    axs[0].set_yscale("log"); axs[2].set_yscale("log")
    axs[1].text(n_real, axs[1].get_ylim()[0], " copias rotadas →", fontsize=7, color="gray", va="bottom")
    fig.legend(handles=lineas, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Búsqueda por significado al crecer el corpus")
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(FIG / "busqueda_escala.png", dpi=160); plt.close("all")


def main():
    global RES, FIG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experimento", nargs="?", default="base", choices=["base", "multiprobe", "proyecciones", "escala"])
    ap.add_argument("--emb", default="data/procesado/embeddings.npy")
    ap.add_argument("--consultas", type=int, default=1000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--res", default=str(RES), help="carpeta de resultados (csv/json)")
    ap.add_argument("--fig", default=str(FIG), help="carpeta de figuras")
    g = ap.add_argument_group("escala")
    g.add_argument("--replicas", type=int, default=3, help="copias rotadas que se agregan al corpus")
    g.add_argument("--tamanos", type=int, nargs="+", default=[25000, 50000, 100000, 200000, 263539, 500000, 1000000])
    g.add_argument("--lsh-k", type=int, default=16)
    g.add_argument("--lsh-L", type=int, default=32)
    g.add_argument("--sondeos", type=int, default=16)
    g.add_argument("--d-red", type=int, default=0, help="si > 0, agrega reordenar con una proyección aleatoria de d dims")
    g.add_argument("--bits-red", type=int, default=256)
    a = ap.parse_args()
    RES, FIG = Path(a.res), Path(a.fig)
    {"base": exp_base, "multiprobe": exp_multiprobe, "proyecciones": exp_proyecciones, "escala": exp_escala}[a.experimento](a)


if __name__ == "__main__":
    main()
