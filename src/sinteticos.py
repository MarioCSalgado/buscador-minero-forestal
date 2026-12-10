"""Duplicados sintéticos con cambios controlados, para saber cuáles son repetidos de verdad.

Tipos (nivel = fracción del texto afectada):
  reemplazo  cambia una fracción de palabras por otras del vocabulario   (versión editada)
  borrado    borra una fracción de palabras                              (versión resumida)
  corte      corta el final del resumen                                  (resumen truncado por el sitio)
  aviso      agrega un aviso de copyright y un prefijo                   (versión de editorial vs. preprint)
  oraciones  cambia el orden de las oraciones                            (reescritura parcial)
"""
from __future__ import annotations

import random
import re

TIPOS = {
    "reemplazo": [0.05, 0.10, 0.20, 0.30],
    "borrado": [0.05, 0.10, 0.20, 0.30],
    "corte": [0.10, 0.20, 0.30, 0.50],
    "aviso": [0.0],
    "oraciones": [0.0],
}
AVISOS = [
    "© {y} Elsevier Ltd. All rights reserved.",
    "© {y} The Authors. Published by Elsevier B.V. This is an open access article under the CC BY license.",
    "Copyright © {y} Springer Nature Switzerland AG. Part of Springer Nature.",
    "© {y} John Wiley & Sons, Ltd.",
]
_ORACION = re.compile(r"(?<=[.!?])\s+")


def variante(texto: str, tipo: str, nivel: float, rng: random.Random, vocab: list[str]) -> str:
    pal = texto.split()
    if tipo == "reemplazo":
        return " ".join(rng.choice(vocab) if rng.random() < nivel else p for p in pal)
    if tipo == "borrado":
        return " ".join(p for p in pal if rng.random() >= nivel)
    if tipo == "corte":
        return " ".join(pal[: max(1, round(len(pal) * (1 - nivel)))])
    if tipo == "aviso":
        return f"Abstract {texto} {rng.choice(AVISOS).format(y=rng.randint(2005, 2024))}"
    if tipo == "oraciones":
        o = _ORACION.split(texto)
        if len(o) > 2:
            medio = o[1:]
            rng.shuffle(medio)
            o = [o[0]] + medio
        return " ".join(o)
    raise ValueError(tipo)


def generar(textos: list[str], n: int, semilla: int = 1):
    """Devuelve una lista de (indice_original, tipo, nivel, texto_nuevo)."""
    rng = random.Random(semilla)
    vocab = [p for t in rng.sample(textos, min(2000, len(textos))) for p in t.split()]
    combos = [(t, nv) for t, niveles in TIPOS.items() for nv in niveles]
    out = []
    for k in range(n):
        i = rng.randrange(len(textos))
        tipo, nivel = combos[k % len(combos)]
        out.append((i, tipo, nivel, variante(textos[i], tipo, nivel, rng, vocab)))
    return out
