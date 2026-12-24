"""Fase 3: clasificador supervisado de dependencia.

Cada nota ya trae su dependencia del índice del DOF: esa es la
etiqueta, sin etiquetar nada a mano. TF-IDF + regresión logística
predice la dependencia desde el texto de la nota. Se mide con
split estratificado: accuracy, F1 macro y reporte por clase.

Ojo con la fuga de información: el texto de la nota menciona a su
propia dependencia ("Secretaría de Agricultura..."), así que la
accuracy va a salir alta. Es un baseline honesto si se reporta
así; la comparación contra BETO viene después.

Uso:
    python src/clasificador.py
    python src/clasificador.py --min-notas 10
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from temas import STOPWORDS, limpiar

CARACTERES = 3000  # arranque de la nota: título y primeros párrafos


def cargar(carpeta: Path, min_notas: int):
    textos, etiquetas, nombres = [], [], []
    for archivo in sorted(carpeta.glob("dof_*.json")):
        datos = json.loads(archivo.read_text(encoding="utf-8"))
        dependencia = datos.get("dependencia", "").strip()
        if not dependencia:
            continue
        texto = datos.get("titulo", "") + "\n" + "\n".join(
            p["texto"] for p in datos.get("paginas", []))
        textos.append(limpiar(texto[:CARACTERES]))
        etiquetas.append(dependencia)
        nombres.append(archivo.stem)

    # Solo dependencias con suficientes notas para entrenar y probar.
    conteo = Counter(etiquetas)
    validas = {d for d, n in conteo.items() if n >= min_notas}
    datos = [(t, e, n) for t, e, n in zip(textos, etiquetas, nombres)
             if e in validas]
    return datos, conteo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carpeta", type=Path,
                    default=Path("data/procesado/notas"))
    ap.add_argument("--min-notas", type=int, default=10,
                    help="mínimo de notas por dependencia")
    args = ap.parse_args()

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (accuracy_score, classification_report,
                                     f1_score)
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
    except ImportError:
        sys.exit("Falta scikit-learn: pip install scikit-learn")

    datos, conteo = cargar(args.carpeta, args.min_notas)
    if not datos:
        sys.exit("Sin notas con dependencia suficiente. "
                 "Corre notas.py primero o baja --min-notas.")
    textos = [d[0] for d in datos]
    etiquetas = [d[1] for d in datos]
    clases = sorted(set(etiquetas))
    print(f"{len(datos)} notas, {len(clases)} dependencias "
          f"(de {len(conteo)} en total, mínimo {args.min_notas} notas)")
    for dependencia, n in Counter(etiquetas).most_common():
        print(f"  {n:>4}  {dependencia}")

    X_ent, X_pru, y_ent, y_pru = train_test_split(
        textos, etiquetas, test_size=0.25, random_state=42,
        stratify=etiquetas)

    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words=list(STOPWORDS),
                                  max_features=10000, min_df=2,
                                  max_df=0.7, sublinear_tf=True,
                                  ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, C=10,
                                   class_weight="balanced")),
    ])
    modelo.fit(X_ent, y_ent)
    predicciones = modelo.predict(X_pru)

    acc = accuracy_score(y_pru, predicciones)
    f1 = f1_score(y_pru, predicciones, average="macro")
    print(f"\nAccuracy: {acc:.3f}   F1 macro: {f1:.3f}   "
          f"(prueba: {len(y_pru)} notas)")
    print("\n" + classification_report(y_pru, predicciones,
                                       zero_division=0))

    # Errores para revisar a mano: dónde se confunde y por qué.
    salida = args.carpeta / "errores_clasificador.csv"
    with salida.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["real", "predicho", "texto_inicio"])
        for real, pred, texto in zip(y_pru, predicciones, X_pru):
            if real != pred:
                w.writerow([real, pred, texto[:200]])
    print(f"Errores guardados: {salida}")


if __name__ == "__main__":
    main()
