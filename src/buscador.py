"""Fase 4: buscador semántico sobre las notas del DOF.

Embebe cada nota con sentence-transformers multilingüe, guarda
los vectores en un índice FAISS y responde preguntas en lenguaje
natural con las notas más parecidas, citando documento,
dependencia, título y páginas. Sin cita no hay respuesta: cada
resultado trae su fuente.

Primera corrida: crea el índice en data/indice/. Después solo
carga y busca.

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
CARACTERES = 1500


def cargar_notas(carpeta: Path) -> list[dict]:
    notas = []
    for archivo in sorted(carpeta.glob("dof_*.json")):
        datos = json.loads(archivo.read_text(encoding="utf-8"))
        texto = "\n".join(p["texto"] for p in datos.get("paginas", []))
        notas.append({
            "documento": archivo.stem,
            "dependencia": datos.get("dependencia", ""),
            "titulo": datos.get("titulo", ""),
            "pagina_inicio": datos.get("pagina_inicio", ""),
            "pagina_fin": datos.get("pagina_fin", ""),
            "texto": (datos.get("titulo", "") + "\n" + texto)[:CARACTERES],
            "extracto": " ".join(texto.split())[:300],
        })
    return notas


def construir_indice(notas: list[dict], carpeta_indice: Path, modelo):
    import faiss
    from sklearn.preprocessing import normalize

    vectores = modelo.encode([n["texto"] for n in notas],
                             batch_size=32, show_progress_bar=True)
    vectores = normalize(vectores).astype("float32")
    indice = faiss.IndexFlatIP(vectores.shape[1])  # coseno vía IP
    indice.add(vectores)
    carpeta_indice.mkdir(parents=True, exist_ok=True)
    faiss.write_index(indice, str(carpeta_indice / "notas.faiss"))
    (carpeta_indice / "notas.json").write_text(
        json.dumps([{k: v for k, v in n.items() if k != "texto"}
                    for n in notas], ensure_ascii=False, indent=2),
        encoding="utf-8")
    return indice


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
        from sklearn.preprocessing import normalize
    except ImportError:
        sys.exit("Falta: pip install sentence-transformers faiss-cpu "
                 "scikit-learn")

    modelo = SentenceTransformer(MODELO)
    ruta_indice = args.indice / "notas.faiss"
    ruta_notas = args.indice / "notas.json"

    if ruta_indice.exists() and not args.reconstruir:
        indice = faiss.read_index(str(ruta_indice))
        notas = json.loads(ruta_notas.read_text(encoding="utf-8"))
        print(f"Índice cargado: {len(notas)} notas")
    else:
        notas = cargar_notas(args.carpeta)
        if not notas:
            sys.exit(f"Sin notas en {args.carpeta}. Corre notas.py.")
        print(f"Creando índice con {len(notas)} notas...")
        indice = construir_indice(notas, args.indice, modelo)

    vector = normalize(modelo.encode([args.pregunta])).astype("float32")
    similitudes, posiciones = indice.search(vector, args.top)

    print(f"\nPregunta: {args.pregunta}\n")
    for similitud, pos in zip(similitudes[0], posiciones[0]):
        nota = notas[pos]
        print(f"[{similitud:.3f}] {nota['dependencia']}")
        print(f"  {nota['titulo']}")
        print(f"  Fuente: {nota['documento']}, "
              f"páginas {nota['pagina_inicio']}-{nota['pagina_fin']}")
        print(f"  {nota['extracto']}...\n")


if __name__ == "__main__":
    main()
