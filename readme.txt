Búsqueda por similitud en documentos técnicos de minería y forestal
Proyecto semestral, Tópicos en Grandes Volúmenes de Datos 2026, Universidad de Concepción
Franco Ponce Chacana, Mario Salgado Orellana

QUÉ HACE
--------
1. Descarga resúmenes de artículos de minería y forestal desde OpenAlex.
2. Encuentra casi duplicados con MinHash + LSH por bandas (implementación propia en numpy)
   y lo compara con el Jaccard exacto de todos los pares.
3. Convierte cada resumen en un vector de 384 números (all-MiniLM-L6-v2) y compara la
   búsqueda exacta (fuerza bruta) con SimHash (hiperplanos aleatorios): recall@10,
   tiempo por consulta y memoria.

TECNOLOGÍAS
-----------
Python, numpy, scipy, pandas, matplotlib, PyTorch (CPU) y sentence-transformers.
MinHash, LSH por bandas, LSHBloom y SimHash están implementados en src/.

REQUISITOS
----------
Python 3.10 o superior (probado con 3.11). No hay que compilar nada.

    python -m venv .venv
    .venv\Scripts\activate            (Windows)   |   source .venv/bin/activate   (Linux/Mac)
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt

PRUEBA RÁPIDA CON LOS DATOS DE EJEMPLO (unos 3 minutos, sin internet salvo el modelo)
------------------------------------------------------------------------------------
data/muestra/corpus_muestra.jsonl.gz trae 2000 resúmenes ya limpios. Todo lo que genera
la prueba queda en la carpeta prueba/ (no se sube al repositorio), así que no toca los
resultados ni las figuras de la corrida completa.

    python src/pruebas.py               # pruebas de MinHash, LSH, LSHBloom y SimHash (~5 s)
    python src/exp_duplicados.py muestra --corpus data/muestra/corpus_muestra.jsonl.gz --n 1500 --n-sint 300 --res prueba/resultados/duplicados --fig prueba/figuras
    python src/embeddings.py --corpus data/muestra/corpus_muestra.jsonl.gz --out prueba/embeddings.npy
    python src/exp_busqueda.py --emb prueba/embeddings.npy --consultas 200 --res prueba/resultados/busqueda --fig prueba/figuras

Los resultados quedan en prueba/resultados/ y las figuras en prueba/figuras/.

CONSULTAR EL SISTEMA
--------------------
buscar.py recibe un texto o un documento del corpus y muestra los resúmenes más parecidos
(búsqueda híbrida: significado con SimHash + palabras con BM25, ver rag.py; --modo para elegir)
y sus casi duplicados (MinHash + LSH + Jaccard exacto).
Con los datos de ejemplo y los embeddings de la prueba rápida:

    python src/buscar.py --idx 325 --emb prueba/embeddings.npy          # documento 325 de la muestra (tiene 3 copias)
    python src/buscar.py "copper flotation recovery from mine tailings" --emb prueba/embeddings.npy
    python src/buscar.py --id W2038705035 --emb prueba/embeddings.npy   # por id de OpenAlex

Con el corpus completo: --corpus data/procesado/corpus.jsonl.gz --emb data/procesado/embeddings.npy
(~10 s por consulta; la primera vez tarda ~3 min porque arma las claves LSH de las bandas y el
índice BM25, y los guarda junto al corpus en <corpus>.lsh32x4.npz y <corpus>.bm25.npz).

app.py es lo mismo que buscar.py con una página en el navegador: carga todo una vez (12 s con
el corpus completo) y luego cada consulta tarda décimas de segundo. Tiene los tres modos,
resultados con el resumen y las palabras de la consulta marcadas, "Parecidos a este" para
seguir buscando desde un resultado y la lista de casi duplicados. Sólo usa la biblioteca
estándar (sin dependencias nuevas) y escucha únicamente en 127.0.0.1. Ctrl+C para cerrar.

    python src/app.py --emb prueba/embeddings.npy        # abre http://127.0.0.1:8000
    python src/app.py --corpus data/procesado/corpus.jsonl.gz --emb data/procesado/embeddings.npy

Link público: https://minero-forestal.pages.dev . Una función de Cloudflare Pages reenvía cada visita
a la dirección guardada en su KV (clave "url"), que hoy es la app en Azure Container Apps (Brazil South,
1,5 vCPU y 3 GB, escala a cero). Tras un rato sin visitas, la primera tarda ~45 s en arrancar; las
consultas siguientes, menos de 1 s. Para publicar una versión nueva (requiere az login y Docker
Desktop abierto; construye la imagen en el PC y la sube, ~2 GB):

    sh despliegue/subir_azure.sh

Si la URL de la app cambiara: npx wrangler kv key put url "https://..." --namespace-id <id de
wrangler.toml> --remote, dentro de despliegue/cloudflare/.

Alternativa sin Azure, desde el PC: con la app corriendo, compartir.sh abre un túnel de Cloudflare y
hace que el link apunte a él mientras siga abierto; al cerrarlo, el link vuelve a la dirección que
tenía. Requiere cloudflared (winget install --id Cloudflare.cloudflared) y, la primera vez, npm
install y npx wrangler login dentro de despliegue/cloudflare/.

    sh despliegue/cloudflare/compartir.sh

En Windows, iniciar_buscador.bat (doble clic) hace los dos pasos: enciende la app con el corpus
completo, espera a que cargue y abre el túnel. Para apagar, cerrar sus dos ventanas.

rag.py responde una pregunta con Claude citando los resúmenes recuperados [n]. Búsqueda
híbrida: une los 1000 mejores por significado (SimHash) y los 1000 mejores por palabras
(BM25) con Reciprocal Rank Fusion, descarta los casi duplicados entre los 50 primeros
(Jaccard >= 0,5) y pasa 8 al modelo (--modo significado|palabras usa una sola lista). Necesita `pip install anthropic` y credenciales de Anthropic
(`ant auth login` o la variable ANTHROPIC_API_KEY); cada pregunta cuesta centavos de dólar.
Con --sin-llm sólo muestra lo recuperado (gratis; ~13 s con el corpus completo).
La primera vez arma el índice BM25 (~20 s más) y lo guarda en <corpus>.bm25.npz (176 MB con
el corpus completo); si el corpus cambia, se rehace solo.

    python src/rag.py "copper recovery from flotation tailings" --emb prueba/embeddings.npy --sin-llm

exp_hibrido.py elige los parámetros de la fusión (k de RRF y peso de BM25) con 1000 títulos
usados como consulta (acierto = encontrar su propio resumen) y 4 consultas de ejemplo; escribe
resultados/busqueda/hibrido.csv (~2 min, necesita el corpus completo y sus embeddings):

    python src/exp_hibrido.py

CORRIDA COMPLETA
----------------
1. Clave gratuita de OpenAlex en https://openalex.org/settings/api ; guardarla en el
   archivo .openalex_key (una línea, no se sube al repositorio) o en la variable
   OPENALEX_API_KEY. La descarga completa cuesta unos US$0,12 del presupuesto diario de US$1.

    python src/descargar_openalex.py --dominio mineria  --max 200000     (~6 min)
    python src/descargar_openalex.py --dominio forestal --max 200000     (~10 min)
    python src/limpiar.py --muestra 2000
    python src/exp_duplicados.py muestra       # 10 mil docs + 2 mil sintéticos vs. exacto
    python src/exp_duplicados.py escala        # tiempo exacto vs. LSH al crecer n
    python src/exp_duplicados.py completo      # casi duplicados reales en todo el corpus
    python src/exp_duplicados.py shingles      # shingles de palabras vs. de caracteres (copias más editadas)
    python src/exp_duplicados.py bloom         # LSHBloom vs. tablas LSH (necesita corpus_ampliado; ~20 min)
    python src/exp_duplicados.py completo --shingle caracteres --k 6 --t 0.35   # ~7 min, ~2,3 GB de RAM
    python src/embeddings.py                   # ~1,5 h en CPU (se puede reanudar)
    python src/exp_busqueda.py                 # exacto vs. SimHash (Hamming y LSH con tablas)

Los resultados quedan en resultados/ y las figuras en figuras/.

CORPUS AMPLIADO (263 mil: agrega ponencias, capítulos, informes, tesis, etc.)
----------------------------------------------------------------------------
Mismos temas, pero sin limitarse a artículos. Los primeros 203.454 documentos son los
mismos y en el mismo orden que corpus.jsonl.gz. Cuesta unos US$0,06.

    python src/descargar_openalex.py --dominio mineria  --tipos otros --max 300000 --out-dir data/raw_otros_tipos
    python src/descargar_openalex.py --dominio forestal --tipos otros --max 300000 --out-dir data/raw_otros_tipos
    python src/limpiar.py --raw data/raw data/raw_otros_tipos --out data/procesado/corpus_ampliado.jsonl.gz
    python src/exp_duplicados.py completo --corpus data/procesado/corpus_ampliado.jsonl.gz --res resultados/duplicados/ampliado --fig figuras/ampliado
    python src/exp_duplicados.py escala --corpus data/procesado/corpus_ampliado.jsonl.gz --replicas 4 --tamanos 1000 10000 100000 263539 500000 1000000 --res resultados/duplicados/ampliado --fig figuras/ampliado

--replicas 4 llega a 1 millón con copias "re-etiquetadas" del corpus (cada copia con otro
vocabulario): sirven para medir tiempo y memoria, no la calidad. Los dos scripts de
experimentos aceptan --res y --fig para escribir en otras carpetas.

Embeddings y búsqueda sobre el corpus ampliado. --reusar toma los vectores ya calculados
de los textos que se repiten (los primeros 203.454), así que solo calcula ~60 mil (~30 min):

    python src/embeddings.py --corpus data/procesado/corpus_ampliado.jsonl.gz --out data/procesado/embeddings_ampliado.npy --reusar data/procesado/embeddings.npy --reusar-corpus data/procesado/corpus.jsonl.gz
    python src/exp_busqueda.py base         --emb data/procesado/embeddings_ampliado.npy --res resultados/busqueda/ampliado --fig figuras/ampliado
    python src/exp_busqueda.py multiprobe   --emb data/procesado/embeddings_ampliado.npy --res resultados/busqueda/ampliado --fig figuras/ampliado
    python src/exp_busqueda.py proyecciones --emb data/procesado/embeddings_ampliado.npy --res resultados/busqueda/ampliado --fig figuras/ampliado
    python src/exp_busqueda.py escala       --emb data/procesado/embeddings_ampliado.npy --replicas 3 --res resultados/busqueda/ampliado --fig figuras/ampliado

multiprobe: LSH con tablas revisando también los baldes vecinos (k, L y baldes por tabla).
proyecciones: reordenar los candidatos con vectores reducidos (proyección aleatoria o PCA)
en vez de los 384 números. escala: de 25 mil a 1 millón; sobre 263.539 se agregan copias
rotadas al azar de los vectores (sirven para tiempo y memoria, no para la calidad).
embeddings.py guarda sus partes en <salida>_partes/ y solo reusa una parte si los textos
coinciden, así que se puede cortar y volver a correr sin mezclar corpus.

RESULTADOS PRINCIPALES (corpus ampliado, 263.539 resúmenes)
---------------------------------------------------------
Casi duplicados, MinHash + LSH b=32 r=4 (muestra de 10 mil + 2 mil sintéticos):
    F1 0,974 revisando el 0,003 % de los pares        resultados/duplicados/muestra_configs.csv
Corpus completo: 123.796 pares en 3.975 grupos, 138 s   resultados/duplicados/ampliado/completo_resumen.json
1 millón de documentos: 486 s (fuerza bruta: ~35 días)  resultados/duplicados/ampliado/escala.csv
Shingles de 6 caracteres: 95,6 % de las copias (3 palabras: 68 %)   resultados/duplicados/shingles_configs.csv
LSHBloom con 1 millón: 64-101 MB contra 362 MB de la tabla           resultados/duplicados/bloom_escala.csv
Búsqueda, SimHash 256 bits + reordenar 1000: recall@10 0,935, firmas 8 MB (vectores 386 MB)
                                                         resultados/busqueda/ampliado/busqueda.csv
Las figuras de cada experimento están en figuras/ y figuras/ampliado/.

Máquina de las mediciones: Intel Core i7-10750H (6 núcleos), 16 GB de RAM, Windows 10,
Python 3.11.9, numpy 2.4.6, PyTorch 2.15 en CPU. Los tiempos varían hasta ±20 % entre corridas.

ARCHIVOS
--------
avance.ipynb              resumen del avance paso a paso, con resultados (abrir en VS Code o Jupyter)
src/descargar_openalex.py  descarga con la API (reanudable)
src/limpiar.py             limpieza: HTML, textos cortos, textos que no están en inglés
src/minhash_lsh.py         shingles, firmas MinHash, LSH por bandas, Jaccard exacto
src/lshbloom.py            LSHBloom: un filtro de Bloom por banda en vez de tablas
src/sinteticos.py          duplicados sintéticos con cambios controlados
src/exp_duplicados.py      experimentos de casi duplicados
src/embeddings.py          embeddings con all-MiniLM-L6-v2
src/simhash.py             SimHash: firmas + Hamming, índice LSH con tablas (con multi-probe),
                           proyección aleatoria
src/exp_busqueda.py        experimentos de búsqueda por significado (base, multiprobe,
                           proyecciones, escala)
src/buscar.py              consulta: parecidos por significado y casi duplicados de un texto
src/app.py, src/app.html   la misma consulta con interfaz web (servidor local y página)
src/hibrido.py             búsqueda híbrida: BM25, Reciprocal Rank Fusion y recuperar()
src/exp_hibrido.py         elección de los parámetros de la búsqueda híbrida (k de RRF, peso de BM25)
src/rag.py                 pregunta -> respuesta de Claude con citas a los resúmenes (RAG)
src/pruebas.py             pruebas de los algoritmos propios contra la teoría y el cálculo exacto

DATOS
-----
OpenAlex (CC0): https://openalex.org
  minería:  primary_topic en T11933, T13772, T14091, T13065, T14392, T13941, T13857, T13094
  forestal: primary_topic.subfield = 1107 (Forestry)
  ambos:    has_abstract:true, language:en, type:article
Modelo: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
