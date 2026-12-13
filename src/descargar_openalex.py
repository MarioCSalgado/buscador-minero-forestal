"""Descarga resúmenes de minería y forestal desde la API de OpenAlex.

Uso:
    python src/descargar_openalex.py --dominio mineria  --max 50000
    python src/descargar_openalex.py --dominio forestal --max 50000
    python src/descargar_openalex.py --dominio mineria --tipos otros --out-dir data/raw_otros_tipos

--tipos elige qué trabajos: articulos (type:article, el corpus original), otros (todo lo que
no es artículo: ponencias, capítulos, ...) o todos. Con otros/todos el archivo lleva ese sufijo.

Escribe data/raw/openalex_<dominio>.jsonl.gz (un trabajo por línea) y guarda el
cursor en data/raw/openalex_<dominio>.estado.json, así que si se corta (o se acaba
el presupuesto diario de la API) basta con volver a correr el mismo comando. Cada página
se escribe como un miembro gzip completo y el estado guarda hasta qué byte quedó bien escrito:
al reanudar se recorta lo que haya de más (una página a medias o sin cursor guardado).

Presupuesto: un listado con filtros cuesta US$0,0001 por llamada (200 resultados).
Sin clave hay US$0,10/día por IP (~200 mil resultados); con una clave gratuita
(https://openalex.org/settings/api) hay US$1/día. La clave se lee de OPENALEX_API_KEY.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

API = "https://api.openalex.org/works"
PER_PAGE = 200

# Temas (topics) de minería en OpenAlex. Se excluyen a propósito los de "data mining",
# "text mining", etc., que son de computación.
TOPICS_MINERIA = [
    "T11933",  # Mining and Resource Management
    "T13772",  # Geomechanics and Mining Engineering
    "T14091",  # Industrial and Mining Safety
    "T13065",  # Mining Techniques and Economics
    "T14392",  # Geoscience and Mining Technology
    "T13941",  # Geotechnical and Mining Engineering
    "T13857",  # Mining and Industrial Processes
    "T13094",  # Mining and Gasification Technologies
]
SUBFIELD_FORESTRY = "1107"  # Agricultural and Biological Sciences > Forestry

COMUNES = "has_abstract:true,language:en"
FILTROS = {
    "mineria": f"primary_topic.id:{'|'.join(TOPICS_MINERIA)},{COMUNES}",
    "forestal": f"primary_topic.subfield.id:{SUBFIELD_FORESTRY},{COMUNES}",
}
TIPOS = {"articulos": ",type:article", "otros": ",type:!article", "todos": ""}
CAMPOS = "id,doi,title,publication_year,language,type,primary_topic,abstract_inverted_index"


def reconstruir_resumen(inv: dict | None) -> str:
    """OpenAlex entrega el resumen como índice invertido {palabra: [posiciones]}."""
    if not inv:
        return ""
    pos = [(p, w) for w, ps in inv.items() for p in ps]
    pos.sort()
    return " ".join(w for _, w in pos)


def a_registro(w: dict, dominio: str) -> dict:
    t = w.get("primary_topic") or {}
    return {
        "id": w["id"].rsplit("/", 1)[-1],
        "doi": w.get("doi"),
        "titulo": w.get("title") or "",
        "anio": w.get("publication_year"),
        "dominio": dominio,
        "tipo": w.get("type"),
        "topic": t.get("display_name"),
        "subfield": (t.get("subfield") or {}).get("display_name"),
        "resumen": reconstruir_resumen(w.get("abstract_inverted_index")),
    }


def segundos_retry_after(valor: str | None, por_defecto: float) -> float:
    """Retry-After puede venir en segundos ("30") o como fecha HTTP ("Wed, 25 Nov 2026 10:00:00 GMT")."""
    if not valor:
        return por_defecto
    try:
        return max(0.0, float(valor))
    except ValueError:
        pass
    try:
        fecha = parsedate_to_datetime(valor)
        if fecha.tzinfo is None:
            fecha = fecha.replace(tzinfo=timezone.utc)
        return max(0.0, (fecha - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return por_defecto


def ocultar(texto: str, clave: str | None) -> str:
    """Quita la clave de un mensaje (los errores de requests pueden traer la URL completa)."""
    return texto.replace(clave, "***") if clave else texto


def pedir(sesion: requests.Session, params: dict, reintentos: int = 5) -> requests.Response | None:
    """GET con reintentos. Devuelve None si todos los intentos fallaron por la red."""
    clave = params.get("api_key")
    r = None
    for i in range(reintentos):
        try:
            r = sesion.get(API, params=params, timeout=60)
        except requests.RequestException as e:
            r = None
            print(f"  error de red ({type(e).__name__}: {ocultar(str(e), clave)[:200]}); "
                  f"reintento {i + 1}/{reintentos}", file=sys.stderr)
            time.sleep(2 ** i)
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 429 or r.status_code >= 500:
            if r.status_code == 429 and "budget" in r.text.lower():
                return r  # presupuesto diario agotado: no tiene sentido reintentar
            espera = segundos_retry_after(r.headers.get("Retry-After"), 2 ** i)
            print(f"  HTTP {r.status_code}; espero {min(espera, 60):.0f}s", file=sys.stderr)
            time.sleep(min(espera, 60))
            continue
        return r
    return r


def recortar(f_datos: Path, estado: dict) -> None:
    """Deja f_datos con los bytes que el estado da por buenos (lo de más es una página sin terminar)."""
    if "bytes" not in estado or not f_datos.exists():  # estados de antes de guardar los bytes
        return
    tam = f_datos.stat().st_size
    if tam < estado["bytes"]:
        sys.exit(f"{f_datos} tiene {tam} bytes y el estado dice {estado['bytes']}: el archivo se dañó o se reemplazó")
    if tam > estado["bytes"]:
        print(f"Recortando {tam - estado['bytes']} bytes de una página que no terminó de guardarse", file=sys.stderr)
        with open(f_datos, "r+b") as f:
            f.truncate(estado["bytes"])


def guardar_pagina(f_datos: Path, lineas: list[str]) -> int:
    """Agrega las líneas como un miembro gzip completo, lo baja a disco y devuelve el tamaño del archivo."""
    with open(f_datos, "ab") as f:
        with gzip.GzipFile(fileobj=f, mode="ab") as gz:
            gz.write("".join(lineas).encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
        return f.tell()


def guardar_estado(f_estado: Path, estado: dict) -> None:
    tmp = f_estado.with_suffix(".tmp")
    tmp.write_text(json.dumps(estado))
    os.replace(tmp, f_estado)  # atómico: nunca queda un estado a medio escribir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dominio", choices=sorted(FILTROS), required=True)
    ap.add_argument("--max", type=int, default=50000, help="cantidad total de trabajos a tener")
    ap.add_argument("--tipos", choices=sorted(TIPOS), default="articulos")
    ap.add_argument("--out-dir", default="data/raw")
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = f"openalex_{a.dominio}" + ("" if a.tipos == "articulos" else f"_{a.tipos}")
    f_datos = out / f"{base}.jsonl.gz"
    f_estado = out / f"{base}.estado.json"
    estado = json.loads(f_estado.read_text()) if f_estado.exists() else {"cursor": "*", "n": 0}
    if estado["cursor"] is None:
        print(f"{a.dominio}: ya se descargó todo ({estado['n']} trabajos)")
        return
    recortar(f_datos, estado)

    sesion = requests.Session()
    sesion.headers["User-Agent"] = "tmgvd-proyecto-semestral (uso academico)"
    params = {"filter": FILTROS[a.dominio] + TIPOS[a.tipos], "per-page": PER_PAGE, "select": CAMPOS}
    clave = os.environ.get("OPENALEX_API_KEY", "").strip()
    f_clave = Path(__file__).resolve().parent.parent / ".openalex_key"
    if not clave and f_clave.exists():
        clave = f_clave.read_text(encoding="utf-8").strip()
    if clave:
        params["api_key"] = clave
    else:
        print("Aviso: sin clave de API la API no deja paginar más allá de 200 resultados.\n"
              "Saca una gratis en https://openalex.org/settings/api y guárdala en codigo/.openalex_key",
              file=sys.stderr)

    t0 = time.time()
    while estado["n"] < a.max and estado["cursor"] is not None:
        r = pedir(sesion, {**params, "cursor": estado["cursor"]})
        if r is None:
            print("Se detuvo: fallaron todos los intentos de red. Vuelve a correr el mismo comando.",
                  file=sys.stderr)
            break
        if r.status_code != 200:
            print(f"Se detuvo con HTTP {r.status_code}: {ocultar(r.text[:300], clave)}", file=sys.stderr)
            print("Vuelve a correr el mismo comando mañana o con OPENALEX_API_KEY.", file=sys.stderr)
            break
        d = r.json()
        res = d.get("results", [])
        nuevos = res[: a.max - estado["n"]]
        estado["bytes"] = guardar_pagina(
            f_datos, [json.dumps(a_registro(w, a.dominio), ensure_ascii=False) + "\n" for w in nuevos])
        estado["n"] += len(nuevos)
        estado["cursor"] = d["meta"].get("next_cursor") if res else None
        estado["total_disponible"] = d["meta"].get("count")
        guardar_estado(f_estado, estado)
        quedan = r.headers.get("X-RateLimit-Remaining-USD", "?")
        print(f"{a.dominio}: {estado['n']}/{min(a.max, estado['total_disponible'] or a.max)} "
              f"({time.time() - t0:.0f}s, presupuesto restante US${quedan})", flush=True)
    print(f"Listo: {estado['n']} trabajos en {f_datos}")


if __name__ == "__main__":
    main()
