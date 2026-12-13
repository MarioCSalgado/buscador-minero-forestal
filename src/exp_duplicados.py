"""Experimentos de detección de casi duplicados con MinHash + LSH.

  python src/exp_duplicados.py muestra    # muestra + sintéticos, contra Jaccard exacto de TODOS los pares
  python src/exp_duplicados.py escala     # tiempo exacto (todos los pares) vs. LSH al crecer n
  python src/exp_duplicados.py completo   # corpus entero: cuántos casi duplicados reales hay
  python src/exp_duplicados.py shingles   # shingles de palabras vs. de caracteres en la muestra
  python src/exp_duplicados.py bloom      # LSHBloom (filtro de Bloom por banda) vs. tablas LSH

Resultados en resultados/duplicados/ y figuras en figuras/ (se cambian con --res y --fig).
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import minhash_lsh as ml
import sinteticos

RES = Path("resultados/duplicados")  # se cambian con --res y --fig
FIG = Path("figuras")
CONFIGS = [(8, 16), (16, 8), (20, 6), (32, 4), (42, 3), (64, 2)]  # (b, r), b*r <= 128


def cargar(corpus: str) -> list[dict]:
    with gzip.open(corpus, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


# ---------------------------------------------------------------- Jaccard exacto de todos los pares
def jaccard_todos(conjuntos: list[np.ndarray], j_min: float = 0.05, bloque: int = 2000):
    """Jaccard exacto de todos los pares (i<j) vía matriz dispersa X·Xᵀ. Devuelve pares con J >= j_min."""
    todos = np.concatenate(conjuntos)
    _, col = np.unique(todos, return_inverse=True)
    largos = np.array([len(s) for s in conjuntos])
    fila = np.repeat(np.arange(len(conjuntos)), largos)
    X = sp.csr_matrix((np.ones(len(col), dtype=np.float32), (fila, col)),
                      shape=(len(conjuntos), col.max() + 1))
    XT = X.T.tocsc()
    I, J, V = [], [], []
    for s in range(0, X.shape[0], bloque):
        inter = (X[s:s + bloque] @ XT).tocoo()
        i = inter.row + s
        m = inter.col > i
        i, j, v = i[m], inter.col[m], inter.data[m]
        jac = v / (largos[i] + largos[j] - v)
        k = jac >= j_min
        I.append(i[k]); J.append(j[k]); V.append(jac[k])
    return np.concatenate(I), np.concatenate(J), np.concatenate(V)


def a_clave(i, j, n):
    return np.asarray(i, dtype=np.int64) * n + np.asarray(j, dtype=np.int64)


# ---------------------------------------------------------------- experimento 1: muestra
def exp_muestra(a):
    docs = cargar(a.corpus)
    rng = random.Random(a.semilla)
    base = [d["texto"] for d in rng.sample(docs, a.n)]
    sint = sinteticos.generar(base, a.n_sint, semilla=a.semilla)
    textos = base + [s[3] for s in sint]
    n = len(textos)
    print(f"muestra: {a.n} documentos + {a.n_sint} sintéticos = {n}")

    t0 = time.perf_counter()
    S = ml.shingles_lote(textos, k=3)
    t_sh = time.perf_counter() - t0

    t0 = time.perf_counter()
    gi, gj, gv = jaccard_todos(S, j_min=0.05)
    t_exacto = time.perf_counter() - t0
    print(f"exacto (todos los pares): {t_exacto:.1f}s; {len(gi)} pares con J>=0.05")

    t0 = time.perf_counter()
    sig = ml.MinHasher(128, semilla=a.semilla).firmas(S)
    t_sig = time.perf_counter() - t0

    verdad = {t: set(a_clave(gi[gv >= t], gj[gv >= t], n).tolist()) for t in a.umbrales}
    jac_de = dict(zip(a_clave(gi, gj, n).tolist(), gv.tolist()))

    filas, curvas, sint_filas = [], [], []
    bins = np.linspace(0, 1, 21)
    cuenta_bin = np.histogram(gv, bins)[0]
    for b, r in CONFIGS:
        t0 = time.perf_counter()
        ci, cj, info = ml.candidatos_lsh(sig, b, r)
        t_lsh = time.perf_counter() - t0
        t0 = time.perf_counter()
        est = ml.jaccard_estimado(sig, ci, cj)
        t_ver_mh = time.perf_counter() - t0
        t0 = time.perf_counter()
        ml.jaccard_exacto(S, ci[: min(len(ci), 20000)], cj[: min(len(ci), 20000)])
        t_ver_ex = (time.perf_counter() - t0) * len(ci) / max(min(len(ci), 20000), 1)
        claves = a_clave(ci, cj, n)
        for t in a.umbrales:
            V = verdad[t]
            cand = set(claves.tolist())
            ok_c = len(cand & V)
            marcados = set(claves[est >= t].tolist())
            ok_m = len(marcados & V)
            p = ok_m / max(len(marcados), 1)
            rc = ok_m / max(len(V), 1)
            filas.append({
                "b": b, "r": r, "umbral_lsh": round(ml.umbral_aprox(b, r), 3), "t": t,
                "pares_totales": n * (n - 1) // 2, "candidatos": len(ci),
                "fraccion_comparada": len(ci) / (n * (n - 1) / 2),
                "verdaderos": len(V), "recall_candidatos": ok_c / max(len(V), 1),
                "precision_candidatos": ok_c / max(len(cand), 1),
                "precision": p, "recall": rc, "f1": 2 * p * rc / max(p + rc, 1e-12),
                "precision_verif_exacta": 1.0, "recall_verif_exacta": ok_c / max(len(V), 1),
                "t_shingles_s": t_sh, "t_firmas_s": t_sig, "t_lsh_s": t_lsh,
                "t_verif_minhash_s": t_ver_mh, "t_verif_exacta_s": t_ver_ex, "t_exacto_todos_s": t_exacto,
            })
        # curva S empírica: fracción de pares de cada rango de J que quedan como candidatos
        jc = np.array([jac_de.get(k, 0.0) for k in claves.tolist()])
        cand_bin = np.histogram(jc[jc >= 0.05], bins)[0]
        for k in range(len(bins) - 1):
            if bins[k] >= 0.05 and cuenta_bin[k] > 0:
                curvas.append({"b": b, "r": r, "s": (bins[k] + bins[k + 1]) / 2,
                               "empirica": cand_bin[k] / cuenta_bin[k], "pares": int(cuenta_bin[k]),
                               "teorica": float(ml.prob_candidato((bins[k] + bins[k + 1]) / 2, b, r))})
        # sintéticos: ¿se encontró el par original-copia?
        cand = set(claves.tolist())
        for q, (i0, tipo, nivel, _) in enumerate(sint):
            j0 = a.n + q
            k = a_clave(min(i0, j0), max(i0, j0), n).item()
            sint_filas.append({"b": b, "r": r, "tipo": tipo, "nivel": nivel,
                               "jaccard": jac_de.get(k, 0.0), "encontrado": k in cand})
        print(f"  b={b:2d} r={r:2d}: {len(ci):8d} candidatos, {t_lsh:.2f}s")

    RES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(filas); df.to_csv(RES / "muestra_configs.csv", index=False)
    dc = pd.DataFrame(curvas); dc.to_csv(RES / "muestra_curva_s.csv", index=False)
    ds = pd.DataFrame(sint_filas); ds.to_csv(RES / "muestra_sinteticos.csv", index=False)
    meta = {"n_base": a.n, "n_sint": a.n_sint, "n_total": n, "n_perm": 128, "shingle_k": 3,
            "t_exacto_todos_s": t_exacto, "t_firmas_s": t_sig, "t_shingles_s": t_sh,
            "memoria_firmas_MB": sig.nbytes / 2**20,
            "memoria_shingles_MB": sum(s.nbytes for s in S) / 2**20}
    (RES / "muestra_meta.json").write_text(json.dumps(meta, indent=2))
    figuras_muestra(df, dc, ds, a.umbrales[0])
    print(df[df.t == a.umbrales[0]][["b", "r", "umbral_lsh", "candidatos", "fraccion_comparada",
                                     "recall_candidatos", "precision", "recall", "f1", "t_lsh_s"]].to_string(index=False))


def figuras_muestra(df, dc, ds, t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    s = np.linspace(0, 1, 200)
    for (b, r), col in zip([(8, 16), (16, 8), (32, 4), (64, 2)], ["C0", "C1", "C2", "C3"]):
        ax.plot(s, ml.prob_candidato(s, b, r), color=col, lw=1.2, alpha=.6)
        g = dc[(dc.b == b) & (dc.r == r)]
        ax.plot(g.s, g.empirica, "o", color=col, ms=4, label=f"b={b}, r={r}")
    ax.axvline(t, color="gray", ls=":", lw=1)
    ax.set_xlabel("Similitud de Jaccard exacta del par"); ax.set_ylabel("Probabilidad de ser candidato")
    ax.set_title("Curva S: teoría (línea) vs. medida (puntos)")
    ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIG / "dup_curva_s.png", dpi=160)

    g = df[df.t == t].sort_values("umbral_lsh")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(g)); w = .27
    ax.bar(x - w, g.precision, w, label="Precisión")
    ax.bar(x, g.recall, w, label="Recall")
    ax.bar(x + w, g.f1, w, label="F1")
    ax.set_xticks(x, [f"b={b}\nr={r}" for b, r in zip(g.b, g.r)])
    ax2 = ax.twinx(); ax2.plot(x, g.fraccion_comparada * 100, "k.-", label="% de pares comparados")
    ax2.set_ylabel("% de pares comparados"); ax2.set_yscale("log")
    ax.set_ylim(0, 1.32); ax.set_yticks(np.linspace(0, 1, 6)); ax.set_title(f"Casi duplicados (J ≥ {t}) según bandas"); ax.grid(axis="y", alpha=.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center", ncol=2); fig.tight_layout(); fig.savefig(FIG / "dup_configs.png", dpi=160)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    q = ds[(ds.b == 32) & (ds.r == 4)]
    for tipo in ["reemplazo", "borrado", "corte"]:
        h = q[q.tipo == tipo].groupby("nivel").encontrado.mean()
        ax.plot(h.index * 100, h.values, "o-", label=tipo)
    for tipo, mk in [("aviso", "s"), ("oraciones", "^")]:
        ax.plot([0], [q[q.tipo == tipo].encontrado.mean()], mk, ms=8, label=tipo)
    ax.set_xlabel("% del texto modificado"); ax.set_ylabel("Fracción de copias encontradas")
    ax.set_title("Duplicados sintéticos encontrados (b=32, r=4)"); ax.set_ylim(-.03, 1.03)
    ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIG / "dup_sinteticos.png", dpi=160)
    plt.close("all")


# ---------------------------------------------------------------- experimento 2: escalamiento
def shingles_replicados(textos: list[str], n: int, semilla: int = 0) -> list[np.ndarray]:
    """Shingles de n documentos: los textos del corpus y, si n > len(textos), copias "re-etiquetadas".

    La copia c (c >= 1) usa los mismos textos, pero cada shingle se transforma con x XOR K_c, con
    K_c distinto por copia. Es como cambiar el vocabulario de la copia: dentro de ella se conservan
    los mismos duplicados y la misma distribución de Jaccard, y entre copias distintas no hay
    similitud. Sirve para medir tiempo y memoria con más documentos de los que existen, no calidad.
    Los shingles de cada copia se vuelven a calcular desde el texto, para que el tiempo sea real.
    """
    N = len(textos)
    K = np.random.default_rng(semilla).integers(1, 2**31 - 1, size=n // max(N, 1) + 1, dtype=np.uint64)
    out = []
    for c in range(0, n, N):
        S = ml.shingles_lote(textos[: min(N, n - c)])
        if c:
            S = [np.unique((x.astype(np.uint64) ^ K[c // N]) % ml.P).astype(ml.SH) for x in S]
        out.extend(S)
    return out


def exp_escala(a):
    docs = cargar(a.corpus)
    rng = random.Random(a.semilla)
    rng.shuffle(docs)
    textos_todos = [d["texto"] for d in docs]
    filas = []
    for n in a.tamanos:
        if n > len(docs) * a.replicas:
            break
        t0 = time.perf_counter()
        S = shingles_replicados(textos_todos[:n] if n <= len(docs) else textos_todos, n)
        t_sh = time.perf_counter() - t0
        fila = {"n": n, "copias": -(-n // len(docs)), "pares": n * (n - 1) // 2, "t_shingles_s": t_sh}
        # fuerza bruta (todos contra todos): costo medido en 20 mil pares al azar, multiplicado por n(n-1)/2
        pi = np.array([rng.randrange(n) for _ in range(20000)]); pj = np.array([rng.randrange(n) for _ in range(20000)])
        t0 = time.perf_counter(); ml.jaccard_exacto(S, pi, pj)
        fila["t_fuerza_bruta_est_s"] = (time.perf_counter() - t0) / 20000 * fila["pares"]
        if n <= a.max_exacto:
            t0 = time.perf_counter(); jaccard_todos(S, j_min=a.t); fila["t_exacto_s"] = time.perf_counter() - t0
        t0 = time.perf_counter(); sig = ml.MinHasher(128).firmas(S); fila["t_firmas_s"] = time.perf_counter() - t0
        t0 = time.perf_counter(); ci, cj, _ = ml.candidatos_lsh(sig, 32, 4); fila["t_lsh_s"] = time.perf_counter() - t0
        t0 = time.perf_counter(); jac = ml.jaccard_exacto(S, ci, cj); fila["t_verif_s"] = time.perf_counter() - t0
        fila["candidatos"] = len(ci)
        fila["pares_duplicados"] = int((jac >= a.t).sum())
        fila["t_lsh_total_s"] = fila["t_firmas_s"] + fila["t_lsh_s"] + fila["t_verif_s"]
        fila["t_total_con_shingles_s"] = fila["t_lsh_total_s"] + t_sh
        fila["memoria_firmas_MB"] = sig.nbytes / 2**20
        fila["memoria_shingles_MB"] = sum(x.nbytes for x in S) / 2**20
        filas.append(fila)
        print(fila, flush=True)
        del S, sig
    RES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(filas); df.to_csv(RES / "escala.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, axm) = plt.subplots(1, 2, figsize=(11, 4.2))
    e = df.dropna(subset=["t_exacto_s"]) if "t_exacto_s" in df else df.iloc[:0]
    ax.loglog(df.n, df.t_fuerza_bruta_est_s, "^--", color="C3", label="Fuerza bruta: todos contra todos (estimado)")
    ax.loglog(e.n, e.t_exacto_s, "o-", color="C0", label="Exacto con índice invertido (X·Xᵀ disperso)")
    ax.loglog(df.n, df.t_lsh_total_s, "s-", color="C2", label="MinHash + LSH (b=32, r=4) + verificación")
    ax.loglog(df.n, df.t_total_con_shingles_s, "s:", color="C2", alpha=.6, label="ídem, contando los shingles")
    ax.set_xlabel("Número de documentos"); ax.set_ylabel("Tiempo [s]")
    ax.set_title("Escalamiento: exacto vs. LSH"); ax.grid(alpha=.3, which="both")
    axm.loglog(df.n, df.memoria_shingles_MB, "o-", color="C1", label="Shingles (para verificar)")
    axm.loglog(df.n, df.memoria_firmas_MB, "s-", color="C2", label="Firmas MinHash (128 × 4 bytes)")
    axm.set_xlabel("Número de documentos"); axm.set_ylabel("Memoria [MB]")
    axm.set_title("Memoria"); axm.grid(alpha=.3, which="both")
    if (df.copias > 1).any():
        for x in (ax, axm):
            x.axvline(len(docs), color="gray", ls=":", lw=1)
            x.text(len(docs) * 1.08, .02, "copias re-\netiquetadas", transform=x.get_xaxis_transform(), fontsize=7, color="gray")
    ax.legend(fontsize=7); axm.legend(fontsize=7)
    fig.tight_layout(); FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / "dup_escala.png", dpi=160)


# ---------------------------------------------------------------- experimento 4: tipos de shingles
# (nombre, tipo, k, umbral t): el umbral sube o baja según cuánto Jaccard "de fondo" tiene la representación
REPRESENTACIONES = [("palabras-3", "palabras", 3, 0.5), ("palabras-2", "palabras", 2, 0.4),
                    ("caracteres-5", "caracteres", 5, 0.4), ("caracteres-6", "caracteres", 6, 0.35)]
CONFIGS_SH = [(32, 4), (42, 3), (25, 5), (21, 6)]


def exp_shingles(a):
    """Muestra + sintéticos con varias representaciones: copias encontradas, candidatos y tiempo."""
    docs = cargar(a.corpus)
    rng = random.Random(a.semilla)
    base = [d["texto"] for d in rng.sample(docs, a.n)]
    sint = sinteticos.generar(base, a.n_sint, semilla=a.semilla)
    textos = base + [s[3] for s in sint]
    n = len(textos)
    k_sint = a_clave([min(s[0], a.n + q) for q, s in enumerate(sint)],
                     [max(s[0], a.n + q) for q, s in enumerate(sint)], n)
    print(f"muestra: {a.n} documentos + {a.n_sint} sintéticos = {n}")

    # Pares que ya son duplicados con la representación del avance: no son "nuevos".
    S3 = ml.shingles_lote(textos, 3)
    i3, j3, _ = jaccard_todos(S3, j_min=0.5)
    ya = a_clave(i3, j3, n)

    filas, por_tipo = [], []
    for nombre, tipo, k, t in REPRESENTACIONES:
        t0 = time.perf_counter(); S = ml.shingles_lote(textos, k, tipo); t_sh = time.perf_counter() - t0
        t0 = time.perf_counter(); sig = ml.MinHasher(128, semilla=a.semilla).firmas(S); t_sig = time.perf_counter() - t0
        gi, gj, gv = jaccard_todos(S, j_min=t)  # verdad: todos los pares con J >= t en esta representación
        verdad = a_clave(gi, gj, n)
        base_base = (gi < a.n) & (gj < a.n)
        for b, r in CONFIGS_SH:
            t0 = time.perf_counter(); ci, cj, info = ml.candidatos_lsh(sig, b, r); t_lsh = time.perf_counter() - t0
            t0 = time.perf_counter(); jac = ml.jaccard_exacto(S, ci, cj); t_ver = time.perf_counter() - t0
            ok = a_clave(ci[jac >= t], cj[jac >= t], n)
            hallado = np.isin(k_sint, ok)
            nuevos = np.isin(verdad[base_base], ok) & ~np.isin(verdad[base_base], ya)
            filas.append({
                "representacion": nombre, "t": t, "b": b, "r": r,
                "umbral_lsh": round(ml.umbral_aprox(b, r), 3), "prob_teorica_en_t": float(ml.prob_candidato(t, b, r)),
                "candidatos": len(ci), "fraccion_comparada": len(ci) / (n * (n - 1) / 2),
                "pares_verdaderos": len(verdad), "recall_pares": np.isin(verdad, ok).mean() if len(verdad) else 1.0,
                "sinteticos_encontrados": hallado.mean(),
                "pares_reales_nuevos": int(nuevos.sum()),
                "shingles_por_doc": float(np.mean([len(s) for s in S])),
                "memoria_shingles_MB": sum(s.nbytes for s in S) / 2**20,
                "t_shingles_s": t_sh, "t_firmas_s": t_sig, "t_lsh_s": t_lsh, "t_verif_s": t_ver,
            })
            for (_, tp, nv, _), h in zip(sint, hallado):
                por_tipo.append({"representacion": nombre, "b": b, "r": r, "tipo": tp, "nivel": nv, "encontrado": h})
            f = filas[-1]
            print(f"  {nombre:13s} t={t} b={b:2d} r={r}: {len(ci):7d} candidatos "
                  f"({f['fraccion_comparada']:.1e}), sintéticos {f['sinteticos_encontrados']:.3f}, "
                  f"recall pares {f['recall_pares']:.3f}, nuevos {f['pares_reales_nuevos']}", flush=True)

    RES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(filas); df.to_csv(RES / "shingles_configs.csv", index=False)
    dt = pd.DataFrame(por_tipo); dt.to_csv(RES / "shingles_sinteticos.csv", index=False)
    figura_shingles(df, dt)


def figura_shingles(df, dt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    # para cada representación, la configuración (b, r) con mejor recall de pares entre las que
    # comparan menos de 1 de cada 10 mil pares
    mejor = {}
    for nombre, g in df.groupby("representacion", sort=False):
        h = g[g.fraccion_comparada < 1e-4]
        mejor[nombre] = (h if len(h) else g).sort_values("recall_pares").iloc[-1]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, tipo in zip(axs, ["reemplazo", "borrado"]):
        for nombre, f in mejor.items():
            q = dt[(dt.representacion == nombre) & (dt.b == f.b) & (dt.r == f.r) & (dt.tipo == tipo)]
            h = q.groupby("nivel").encontrado.mean()
            ax.plot(h.index * 100, h.values, "o-", label=f"{nombre} (J ≥ {f.t}, b={f.b}, r={f.r})")
        ax.set_xlabel(f"% de palabras con {tipo}"); ax.set_title(f"Copias con {tipo}"); ax.grid(alpha=.3)
    axs[0].set_ylabel("Fracción de copias encontradas"); axs[0].set_ylim(-.03, 1.03)
    axs[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "dup_shingles.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------- experimento 5: LSHBloom
P_BLOOM = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]


def _fila_metodo(nombre, marcado, verdad, n_base, info_mem, t):
    vp = int((marcado & verdad).sum())
    return {"metodo": nombre, "marcados": int(marcado.sum()), "verdaderos": int(verdad.sum()),
            "precision": vp / max(int(marcado.sum()), 1), "recall": vp / max(int(verdad.sum()), 1),
            "sinteticos_encontrados": float(marcado[n_base:].mean()) if len(marcado) > n_base else np.nan,
            "memoria_indice_MB": info_mem, "t_indice_s": t}


def exp_bloom(a):
    """LSHBloom vs. LSH con tabla vs. LSH + verificación: muestra (calidad) y escala (tiempo, memoria)."""
    import lshbloom as lb
    b, r = a.b, a.r
    # ---- parte 1: muestra + sintéticos contra el Jaccard exacto
    docs = cargar(a.corpus)
    rng = random.Random(a.semilla)
    base = [d["texto"] for d in rng.sample(docs, a.n)]
    sint = sinteticos.generar(base, a.n_sint, semilla=a.semilla)
    textos = base + [s[3] for s in sint]
    n = len(textos)
    S = ml.shingles_lote(textos)
    gi, gj, gv = jaccard_todos(S, j_min=a.t)
    verdad = np.zeros(n, dtype=bool); verdad[gj] = True   # duplicado de algún documento anterior
    sig = ml.MinHasher(128, semilla=a.semilla).firmas(S)
    K = lb.claves_bandas(sig, b, r)
    filas = []
    t0 = time.perf_counter()
    ci, cj, _ = ml.candidatos_lsh(sig, b, r); jac = ml.jaccard_exacto(S, ci, cj)
    t_ver = time.perf_counter() - t0
    m = np.zeros(n, dtype=bool); m[cj[jac >= a.t]] = True
    filas.append(_fila_metodo("LSH + verificación (actual)", m, verdad, a.n,
                              (sig.nbytes + sum(s.nbytes for s in S)) / 2**20, t_ver))
    tab, it = lb.dedup_tabla(K)
    filas.append(_fila_metodo("LSH con tabla, sin verificar", tab, verdad, a.n, it["memoria_claves_MB"], it["t_s"]))
    for p in P_BLOOM:
        blo, ib = lb.dedup_bloom(K, p)
        f = _fila_metodo(f"LSHBloom p={p:g}", blo, verdad, a.n, ib["memoria_MB"], ib["t_s"])
        f.update({"p_doc": p, "bits_por_clave": ib["bits_por_clave"], "k_hash": ib["k"],
                  "marcados_extra_vs_tabla": int((blo & ~tab).sum()),
                  "extra_esperado": lb.falsos_positivos_esperados(n, b, ib["m"], ib["k"], ~tab)})
        filas.append(f)
    df = pd.DataFrame(filas)
    print(df[["metodo", "marcados", "precision", "recall", "sinteticos_encontrados",
              "memoria_indice_MB", "t_indice_s"]].round(4).to_string(index=False), flush=True)
    del S, sig, K

    # ---- parte 2: tiempo y memoria al crecer n (corpus ampliado + copias re-etiquetadas)
    docs = cargar(a.corpus_escala)
    rng = random.Random(a.semilla); rng.shuffle(docs)
    textos = [d["texto"] for d in docs]
    esc = []
    for n in a.tamanos:
        if n > len(textos) * a.replicas:
            break
        S = shingles_replicados(textos[:n] if n <= len(textos) else textos, n)
        sig = ml.MinHasher(128).firmas(S); del S
        K = lb.claves_bandas(sig, b, r)
        fila = {"n": n, "copias": -(-n // len(textos)), "memoria_firmas_MB": sig.nbytes / 2**20}
        del sig
        tab, it = lb.dedup_tabla(K)
        fila.update({"tabla_t_s": it["t_s"], "tabla_claves_MB": it["memoria_claves_MB"],
                     "tabla_con_ids_MB": it["memoria_con_ids_MB"], "tabla_marcados": int(tab.sum())})
        for p in a.p_escala:
            blo, ib = lb.dedup_bloom(K, p)
            fila.update({f"bloom_{p:g}_t_s": ib["t_s"], f"bloom_{p:g}_MB": ib["memoria_MB"],
                         f"bloom_{p:g}_extra": int((blo & ~tab).sum()),
                         f"bloom_{p:g}_extra_esperado": lb.falsos_positivos_esperados(n, b, ib["m"], ib["k"], ~tab)})
        esc.append(fila)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in fila.items()}, flush=True)
        del K
    de = pd.DataFrame(esc)

    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "bloom_muestra.csv", index=False)
    de.to_csv(RES / "bloom_escala.csv", index=False)
    figura_bloom(df, de, a.p_escala)


def figura_bloom(df, de, p_escala):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(df)); w = .38
    a1.bar(x - w / 2, df.precision, w, label="Precisión")
    a1.bar(x + w / 2, df.recall, w, label="Recall")
    etiquetas = [m.replace("LSH + verificación (actual)", "LSH +\nverificación").replace("LSH con tabla, sin verificar", "LSH tabla\nsin verificar")
                 .replace("LSHBloom ", "Bloom\n") for m in df.metodo]
    a1.set_xticks(x, etiquetas, fontsize=7)
    for xi, mb in zip(x, df.memoria_indice_MB):
        a1.text(xi, 1.02, f"{mb:.2g} MB", ha="center", fontsize=6.5, color="gray")
    a1.set_ylim(0, 1.12); a1.set_title("Muestra: documentos marcados como duplicados"); a1.legend(fontsize=7, loc="lower left")
    a1.grid(axis="y", alpha=.3)
    a2.loglog(de.n, de.memoria_firmas_MB, "s-", color="C2", label="Firmas MinHash (método actual)")
    a2.loglog(de.n, de.tabla_con_ids_MB, "o-", color="C0", label="Tabla LSH con ids de documento")
    a2.loglog(de.n, de.tabla_claves_MB, "o--", color="C0", alpha=.6, label="Tabla LSH, sólo claves")
    for p, c in zip(p_escala, ["C3", "C1", "C4"]):
        a2.loglog(de.n, de[f"bloom_{p:g}_MB"], "^-", color=c, label=f"LSHBloom p={p:g}")
    a2.set_xlabel("Número de documentos"); a2.set_ylabel("Memoria del índice [MB]")
    a2.set_title("Memoria al crecer n"); a2.grid(alpha=.3, which="both"); a2.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "dup_bloom.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------- experimento 3: corpus completo
def _flujo_completo(textos, b, r, t=None, tipo="palabras", k=3):
    """Shingles -> firmas -> LSH -> verificación. Si se pasa t, guarda ahí los tiempos."""
    def paso(nombre, f):
        t0 = time.perf_counter(); out = f()
        if t is not None:
            t[nombre] = time.perf_counter() - t0
        return out
    S = paso("shingles", lambda: ml.shingles_lote(textos, k, tipo))
    sig = paso("firmas", lambda: ml.MinHasher(128).firmas(S))
    ci, cj, info = paso("lsh", lambda: ml.candidatos_lsh(sig, b, r))
    jac = paso("verificacion", lambda: ml.jaccard_exacto(S, ci, cj))
    return S, sig, ci, cj, info, jac


def tamanos_grupos(n: int, pi: np.ndarray, pj: np.ndarray) -> np.ndarray:
    """Tamaño de cada grupo de duplicados: componentes conexas del grafo de pares (i, j)."""
    from scipy.sparse.csgraph import connected_components
    g = sp.coo_matrix((np.ones(len(pi), np.int8), (pi, pj)), shape=(n, n))
    return np.bincount(connected_components(g, directed=False)[1])


def exp_completo(a):
    docs = cargar(a.corpus)
    n = len(docs)
    textos = [d["texto"] for d in docs]
    # Pasada 1: tiempos, sin tracemalloc (tracemalloc hace ~5 veces más lentos los shingles).
    t = {}
    S, sig, ci, cj, info, jac = _flujo_completo(textos, a.b, a.r, t, a.shingle, a.k)
    # Pasada 2: sólo memoria máxima, con tracemalloc (se libera la primera para no sumar ambas).
    datos_firmas_MB, datos_shingles_MB = sig.nbytes / 2**20, sum(s.nbytes for s in S) / 2**20
    del S, sig
    tracemalloc.start()
    _flujo_completo(textos, a.b, a.r, None, a.shingle, a.k)
    pico = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    m = jac >= a.t
    pi, pj, pv = ci[m], cj[m], jac[m]

    tam = tamanos_grupos(n, pi, pj)

    resumen = {
        "documentos": n, "shingle": a.shingle, "k": a.k, "b": a.b, "r": a.r, "t": a.t,
        "pares_totales": n * (n - 1) // 2, "candidatos": int(len(ci)),
        "fraccion_comparada": len(ci) / (n * (n - 1) / 2),
        "pares_duplicados": int(m.sum()), "pares_identicos": int((pv >= 0.999).sum()),
        "grupos": int((tam > 1).sum()), "docs_en_grupos": int(tam[tam > 1].sum()),
        "docs_sobrantes": int((tam[tam > 1] - 1).sum()), "grupo_mas_grande": int(tam.max()),
        "baldes_grandes_ignorados": info["baldes_grandes"],
        "tiempos_s": t, "memoria_pico_MB": pico,
        "memoria_firmas_MB": datos_firmas_MB, "memoria_shingles_MB": datos_shingles_MB,
        "cruzados_mineria_forestal": int(sum(docs[x]["dominio"] != docs[y]["dominio"] for x, y in zip(pi, pj))),
    }
    RES.mkdir(parents=True, exist_ok=True)
    sufijo = "" if (a.shingle, a.k) == ("palabras", 3) else f"_{a.shingle}{a.k}"
    (RES / f"completo_resumen{sufijo}.json").write_text(json.dumps(resumen, indent=2))
    ej = pd.DataFrame({"i": pi, "j": pj, "jaccard": pv})
    ej["id_i"] = [docs[x]["id"] for x in pi]; ej["id_j"] = [docs[x]["id"] for x in pj]
    ej["titulo_i"] = [docs[x]["titulo"][:120] for x in pi]; ej["titulo_j"] = [docs[x]["titulo"][:120] for x in pj]
    ej["anio_i"] = [docs[x]["anio"] for x in pi]; ej["anio_j"] = [docs[x]["anio"] for x in pj]
    ej.sort_values("jaccard").to_csv(RES / f"completo_pares{sufijo}.csv", index=False)
    print(json.dumps(resumen, indent=2))


def main():
    global RES, FIG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experimento", choices=["muestra", "escala", "completo", "shingles", "bloom"])
    ap.add_argument("--corpus", default="data/procesado/corpus.jsonl.gz")
    ap.add_argument("--n", type=int, default=10000, help="documentos de la muestra")
    ap.add_argument("--n-sint", type=int, default=2000, help="duplicados sintéticos agregados")
    ap.add_argument("--umbrales", type=float, nargs="+", default=[0.5, 0.8])
    ap.add_argument("--tamanos", type=int, nargs="+", default=[1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000])
    ap.add_argument("--max-exacto", type=int, default=50000)
    ap.add_argument("--replicas", type=int, default=1,
                    help="escala: copias re-etiquetadas del corpus para pasar de su tamaño (ver shingles_replicados)")
    ap.add_argument("--b", type=int, default=32)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--t", type=float, default=0.5)
    ap.add_argument("--shingle", choices=["palabras", "caracteres"], default="palabras", help="completo: tipo de shingle")
    ap.add_argument("--k", type=int, default=3, help="completo: palabras o caracteres por shingle")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--corpus-escala", default="data/procesado/corpus_ampliado.jsonl.gz", help="bloom: corpus de la parte de escala")
    ap.add_argument("--p-escala", type=float, nargs="+", default=[1e-2, 1e-4], help="bloom: tasas de falsos positivos en la escala")
    ap.add_argument("--res", default=str(RES), help="carpeta de resultados (csv/json)")
    ap.add_argument("--fig", default=str(FIG), help="carpeta de figuras")
    a = ap.parse_args()
    RES, FIG = Path(a.res), Path(a.fig)
    {"muestra": exp_muestra, "escala": exp_escala, "completo": exp_completo,
     "shingles": exp_shingles, "bloom": exp_bloom}[a.experimento](a)


if __name__ == "__main__":
    main()
