"""Fase 3, experimento: temas con embeddings densos vs TF-IDF.

Mismos documentos y mismo k que temas.py, solo cambia el vector:
sentence-transformers multilingüe en vez de TF-IDF. Compara
silhouette y deja temas_embeddings.csv. Las palabras clave de
cada tema se sacan con TF-IDF sobre los documentos del grupo,
porque el centroide denso no se puede leer como palabras.

Solo se embeben los primeros caracteres de cada nota (título y
arranque): el tema se decide al principio.

Instalación:
    pip install sentence-transformers scikit-learn

Uso:
    python src/temas_embeddings.py --carpeta data/procesado/notas --k 12
    python src/temas_embeddings.py --k 12 --fragmentos
        # vector por nota = promedio de embeddings de sus
        # fragmentos de 1,000 caracteres (todo el contenido,
        # no solo el arranque con fórmula jurídica)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from temas import STOPWORDS, limpiar

MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
CARACTERES = 1000


def cargar(carpeta: Path) -> tuple[list[str], list[str]]:
    nombres, textos = [], []
    for archivo in sorted(carpeta.glob("dof_*.json")):
        datos = json.loads(archivo.read_text(encoding="utf-8"))
        texto = datos.get("titulo", "") + "\n" + "\n".join(
            p["texto"] for p in datos.get("paginas", []))
        if texto.strip():
            nombres.append(archivo.stem)
            textos.append(texto)
    return nombres, textos


def embeber(modelo, textos: list[str], por_fragmentos: bool):
    """Un vector por nota: arranque de 1,000 caracteres, o
    promedio de fragmentos de toda la nota."""
    import numpy as np

    if not por_fragmentos:
        return modelo.encode([t[:CARACTERES] for t in textos],
                             batch_size=32, show_progress_bar=True)

    from buscador import fragmentar

    fragmentos, dueno = [], []
    for i, texto in enumerate(textos):
        for fragmento in fragmentar(texto):
            fragmentos.append(fragmento)
            dueno.append(i)
    print(f"{len(fragmentos)} fragmentos de {len(textos)} notas")
    vectores_frag = modelo.encode(fragmentos, batch_size=32,
                                  show_progress_bar=True)
    vectores = np.zeros((len(textos), vectores_frag.shape[1]))
    conteo = np.zeros(len(textos))
    for vector, i in zip(vectores_frag, dueno):
        vectores[i] += vector
        conteo[i] += 1
    return vectores / conteo[:, None]


def palabras_clave(textos: list[str], etiquetas, k: int,
                   n_palabras: int) -> dict[int, list[str]]:
    """TF-IDF solo para nombrar los grupos que salieron densos."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np

    limpios = [limpiar(t) for t in textos]
    vectorizador = TfidfVectorizer(stop_words=list(STOPWORDS),
                                   max_features=5000, min_df=2,
                                   max_df=0.7, sublinear_tf=True,
                                   ngram_range=(1, 2))
    X = vectorizador.fit_transform(limpios)
    vocabulario = vectorizador.get_feature_names_out()
    resultado = {}
    for grupo in range(k):
        filas = [i for i, e in enumerate(etiquetas) if e == grupo]
        if not filas:
            resultado[grupo] = []
            continue
        promedio = np.asarray(X[filas].mean(axis=0)).ravel()
        indices = promedio.argsort()[::-1][:n_palabras]
        resultado[grupo] = [vocabulario[i] for i in indices]
    return resultado


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carpeta", type=Path,
                    default=Path("data/procesado/notas"))
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--modelo", default=MODELO)
    ap.add_argument("--palabras", type=int, default=10)
    ap.add_argument("--fragmentos", action="store_true",
                    help="promediar embeddings de fragmentos de "
                         "toda la nota en vez del arranque")
    args = ap.parse_args()

    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import normalize
    except ImportError:
        sys.exit("Falta: pip install sentence-transformers scikit-learn")

    nombres, textos = cargar(args.carpeta)
    if len(nombres) < 3:
        sys.exit(f"Solo hay {len(nombres)} documentos en {args.carpeta}.")
    print(f"{len(nombres)} documentos, modelo {args.modelo}")

    modelo = SentenceTransformer(args.modelo)
    vectores = embeber(modelo, textos, args.fragmentos)
    # Normalizar: KMeans sobre vectores unitarios agrupa por
    # similitud coseno, que es lo que importa en embeddings.
    vectores = normalize(vectores)
    print(f"Embeddings: {vectores.shape}")

    k = min(args.k, len(nombres))
    etiquetas = KMeans(n_clusters=k, n_init=10,
                       random_state=42).fit_predict(vectores)
    sil = silhouette_score(vectores, etiquetas)
    print(f"k={k}: silhouette {sil:.3f} "
          f"(comparar contra el de temas.py con el mismo k)")

    palabras = palabras_clave(textos, etiquetas, k, args.palabras)
    for grupo in range(k):
        docs = [n for n, e in zip(nombres, etiquetas) if e == grupo]
        print(f"\nTema {grupo} ({len(docs)} documentos): "
              f"{', '.join(palabras[grupo])}")
        for doc in docs[:5]:
            print(f"    {doc}")

    salida = args.carpeta / "temas_embeddings.csv"
    with salida.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["documento", "tema", "palabras_clave"])
        for nombre, grupo in zip(nombres, etiquetas):
            w.writerow([nombre, grupo, " ".join(palabras[grupo])])
    print(f"\nGuardado: {salida}")


if __name__ == "__main__":
    main()
