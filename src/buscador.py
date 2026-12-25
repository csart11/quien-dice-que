"""Fase 4: buscador semántico sobre las notas del DOF.

Cada nota se parte en fragmentos de ~1,000 caracteres y cada
fragmento se embebe por separado: el arranque de una nota del
DOF es fórmula jurídica ("Al margen un sello...") y el tema
real puede aparecer páginas después. Buscar por fragmento y
deduplicar por nota recupera mucho mejor que un vector por nota.

Los vectores viven en un índice FAISS; cada resultado cita
documento, dependencia, título y páginas. Sin cita no hay
respuesta.

Primera corrida: crea el índice en data/indice/. Después solo
carga y busca. Al recolectar más días: --reconstruir.

Instalación:
    pip install sentence-transformers faiss-cpu

Uso:
    python src/buscador.py "qué se publicó sobre aguacate"
    python src/buscador.py "precios de gasolina" --top 5
    python src/buscador.py --reconstruir "tasas de interés"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
TAM_FRAGMENTO = 1000
SOLAPE = 200


def fragmentar(texto: str) -> list[str]:
    texto = " ".join(texto.split())
    if len(texto) <= TAM_FRAGMENTO:
        return [texto] if texto else []
    fragmentos = []
    paso = TAM_FRAGMENTO - SOLAPE
    for inicio in range(0, len(texto), paso):
        fragmento = texto[inicio:inicio + TAM_FRAGMENTO]
        if len(fragmento) > 100:
            fragmentos.append(fragmento)
        if inicio + TAM_FRAGMENTO >= len(texto):
            break
    return fragmentos


def cargar_fragmentos(carpeta: Path) -> list[dict]:
    fragmentos = []
    for archivo in sorted(carpeta.glob("dof_*.json")):
        datos = json.loads(archivo.read_text(encoding="utf-8"))
        texto = "\n".join(p["texto"] for p in datos.get("paginas", []))
        completo = datos.get("titulo", "") + "\n" + texto
        for fragmento in fragmentar(completo):
            fragmentos.append({
                "documento": archivo.stem,
                "dependencia": datos.get("dependencia", ""),
                "titulo": datos.get("titulo", ""),
                "pagina_inicio": datos.get("pagina_inicio", ""),
                "pagina_fin": datos.get("pagina_fin", ""),
                "texto": fragmento,
                "extracto": fragmento[:300],
            })
    return fragmentos


def construir_indice(fragmentos: list[dict], carpeta_indice: Path, modelo):
    import faiss
    from sklearn.preprocessing import normalize

    vectores = modelo.encode([f["texto"] for f in fragmentos],
                             batch_size=32, show_progress_bar=True)
    vectores = normalize(vectores).astype("float32")
    indice = faiss.IndexFlatIP(vectores.shape[1])  # coseno vía IP
    indice.add(vectores)
    carpeta_indice.mkdir(parents=True, exist_ok=True)
    faiss.write_index(indice, str(carpeta_indice / "notas.faiss"))
    (carpeta_indice / "notas.json").write_text(
        json.dumps(fragmentos, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return indice


def _normalizar(texto: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", texto.lower())
                   if unicodedata.category(c) != "Mn")


def buscar(indice, fragmentos: list[dict], modelo,
           pregunta: str, top: int) -> list[tuple[float, dict]]:
    """Búsqueda híbrida: similitud semántica + palabras clave.

    Solo semántica, una nota gigante con cientos de fragmentos
    inunda los resultados y una nota corta que dice "aguacate"
    literalmente puede perder. El puntaje combina ambas señales
    y se deduplica por nota.
    """
    from sklearn.preprocessing import normalize

    vector = normalize(modelo.encode([pregunta])).astype("float32")
    similitudes, posiciones = indice.search(
        vector, min(len(fragmentos), top * 40))
    candidatos = {int(p): float(s)
                  for s, p in zip(similitudes[0], posiciones[0])}

    # Sin stopwords: "qué se publicó sobre aguacate" dejaba
    # "publico" y "sobre" como palabras clave, y "público"
    # aparece en medio DOF. Solo cuentan las palabras con tema.
    from temas import STOPWORDS
    vacias = {_normalizar(p) for p in STOPWORDS} | {
        "publico", "publica", "publicado", "publicada", "publicaron",
        "sobre", "segun", "dice", "dijo", "hizo", "hay", "fue"}
    palabras = [p for p in _normalizar(pregunta).split()
                if len(p) > 3 and p not in vacias]
    puntajes = {}
    for pos, fragmento in enumerate(fragmentos):
        texto = _normalizar(fragmento.get("texto", ""))
        clave = (sum(texto.count(p) for p in palabras) / len(palabras)
                 if palabras else 0)
        if pos in candidatos or clave > 0:
            # Una mención literal ya es señal fuerte: con peso
            # bajo, las notas gigantes ganaban por similitud
            # semántica difusa sin mencionar el tema.
            puntajes[pos] = (0.5 * candidatos.get(pos, 0.0)
                             + 0.5 * min(clave, 2) / 2)

    ordenados = sorted(puntajes.items(), key=lambda x: -x[1])
    vistos, resultados = set(), []
    for pos, puntaje in ordenados:
        fragmento = fragmentos[pos]
        if fragmento["documento"] in vistos:
            continue
        vistos.add(fragmento["documento"])
        resultados.append((puntaje, fragmento))
        if len(resultados) >= top:
            break
    return resultados


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pregunta", help="qué buscar, en lenguaje natural")
    ap.add_argument("--carpeta", type=Path,
                    default=Path("data/procesado/notas"))
    ap.add_argument("--indice", type=Path, default=Path("data/indice"))
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--reconstruir", action="store_true",
                    help="recrear el índice aunque ya exista")
    args = ap.parse_args()

    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("Falta: pip install sentence-transformers faiss-cpu "
                 "scikit-learn")

    modelo = SentenceTransformer(MODELO)
    ruta_indice = args.indice / "notas.faiss"
    ruta_notas = args.indice / "notas.json"

    if ruta_indice.exists() and not args.reconstruir:
        indice = faiss.read_index(str(ruta_indice))
        fragmentos = json.loads(ruta_notas.read_text(encoding="utf-8"))
        print(f"Índice cargado: {len(fragmentos)} fragmentos")
    else:
        fragmentos = cargar_fragmentos(args.carpeta)
        if not fragmentos:
            sys.exit(f"Sin notas en {args.carpeta}. Corre notas.py.")
        notas = len({f["documento"] for f in fragmentos})
        print(f"Creando índice: {notas} notas, "
              f"{len(fragmentos)} fragmentos...")
        indice = construir_indice(fragmentos, args.indice, modelo)

    print(f"\nPregunta: {args.pregunta}\n")
    for similitud, nota in buscar(indice, fragmentos, modelo,
                                  args.pregunta, args.top):
        print(f"[{similitud:.3f}] {nota['dependencia']}")
        print(f"  {nota['titulo']}")
        print(f"  Fuente: {nota['documento']}, "
              f"páginas {nota['pagina_inicio']}-{nota['pagina_fin']}")
        print(f"  {nota['extracto']}...\n")


if __name__ == "__main__":
    main()
