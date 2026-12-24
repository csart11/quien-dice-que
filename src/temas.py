"""Fase 3: temas de los ejemplares, sin etiquetas.

TF-IDF sobre el texto de cada documento + KMeans. Como en Twitch
y Covid: primero se prueba un rango de k con silhouette, se elige
el mejor y se leen las palabras que definen cada grupo para
ponerles nombre a mano.

Deja data/procesado/temas.csv con documento, grupo y las palabras
clave de su grupo.

Instalación:
    pip install scikit-learn

Uso:
    python src/temas.py
    python src/temas.py --k 5        # forzar número de temas
    python src/temas.py --palabras 15
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

# Stopwords del español + muletillas del lenguaje jurídico del DOF,
# que salen en todos los documentos y no distinguen temas.
STOPWORDS = {
    "de", "la", "el", "en", "y", "a", "los", "del", "se", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "es", "lo", "como",
    "más", "pero", "sus", "le", "ya", "o", "este", "sí", "porque",
    "esta", "entre", "cuando", "muy", "sin", "sobre", "también", "me",
    "hasta", "hay", "donde", "quien", "desde", "todo", "nos", "durante",
    "uno", "ni", "contra", "otros", "ese", "eso", "ante", "ellos",
    "esto", "mí", "antes", "algunos", "qué", "unos", "yo", "otro",
    "otras", "otra", "él", "tanto", "esa", "estos", "mucho", "quienes",
    "nada", "muchos", "cual", "poco", "ella", "estar", "estas",
    "algunas", "algo", "nosotros", "mi", "mis", "tú", "te", "ti",
    "tu", "tus", "ellas", "nosotras", "vosotros", "vosotras", "os",
    "mío", "mía", "míos", "mías", "tuyo", "tuya", "tuyos", "tuyas",
    "suyo", "suya", "suyos", "suyas", "nuestro", "nuestra", "nuestros",
    "nuestras", "vuestro", "vuestra", "vuestros", "vuestras", "esos",
    "esas", "estoy", "estás", "está", "estamos", "estáis", "están",
    "esté", "estés", "estemos", "estéis", "estén", "estaré", "estarás",
    "estará", "estaremos", "estaréis", "estarán", "estaría", "estarías",
    "estaríamos", "estaríais", "estarían", "estaba", "estabas",
    "estábamos", "estabais", "estaban", "estuve", "estuviste", "estuvo",
    "estuvimos", "estuvisteis", "estuvieron", "estuviera", "estuvieras",
    "estuviéramos", "estuvierais", "estuvieran", "estuviese",
    "estuvieses", "estuviésemos", "estuvieseis", "estuviesen",
    "estando", "estado", "estada", "estados", "estadas", "estad",
    "he", "has", "ha", "hemos", "habéis", "han", "haya", "hayas",
    "hayamos", "hayáis", "hayan", "habré", "habrás", "habrá", "habremos",
    "habréis", "habrán", "habría", "habrías", "habríamos", "habríais",
    "habrían", "había", "habías", "habíamos", "habíais", "habían",
    "hube", "hubiste", "hubo", "hubimos", "hubisteis", "hubieron",
    "hubiera", "hubieras", "hubiéramos", "hubierais", "hubieran",
    "hubiese", "hubieses", "hubiésemos", "hubieseis", "hubiesen",
    "habiendo", "habido", "habida", "habidos", "habidas",
    "soy", "eres", "somos", "sois", "son", "sea", "seas", "seamos",
    "seáis", "sean", "seré", "serás", "será", "seremos", "seréis",
    "serán", "sería", "serías", "seríamos", "seríais", "serían",
    "era", "eras", "éramos", "erais", "eran", "fui", "fuiste", "fue",
    "fuimos", "fuisteis", "fueron", "fuera", "fueras", "fuéramos",
    "fuerais", "fueran", "fuese", "fueses", "fuésemos", "fueseis",
    "fuesen", "siendo", "sido", "sed",
    "tengo", "tienes", "tiene", "tenemos", "tenéis", "tienen", "tenga",
    "tengas", "tengamos", "tengáis", "tengan", "tendré", "tendrás",
    "tendrá", "tendremos", "tendréis", "tendrán", "tendría",
    "tendrías", "tendríamos", "tendríais", "tendrían", "tenía",
    "tenías", "teníamos", "teníais", "tenían", "tuve", "tuviste",
    "tuvo", "tuvimos", "tuvisteis", "tuvieron", "tuviera", "tuvieras",
    "tuviéramos", "tuvierais", "tuvieran", "tuviese", "tuvieses",
    "tuviésemos", "tuvieseis", "tuviesen", "teniendo", "tenido",
    "tenida", "tenidos", "tenidas", "tened",
    # Lenguaje jurídico ubicuo en el DOF:
    "artículo", "artículos", "fracción", "fracciones", "inciso",
    "párrafo", "apartado", "disposiciones", "presente", "acuerdo",
    "decreto", "ley", "leyes", "reglamento", "publicación", "diario",
    "oficial", "federación", "fecha", "mismo", "misma", "mismos",
    "mismas", "dicho", "dicha", "siguiente", "siguientes", "efecto",
    "efectos", "términos", "establece", "establecido", "establecida",
    "conforme", "respecto", "referido", "referida", "mencionado",
    "mencionada", "señalado", "señalada", "previsto", "prevista",
    "correspondiente", "correspondientes", "aplicable", "aplicables",
    "vigencia", "vigor", "transitorio", "transitorios", "único",
    "primero", "segundo", "tercero", "cuarto", "quinto", "sexto",
    "séptimo", "octavo", "noveno", "décimo", "parte", "capítulo",
    "título", "sección", "numeral", "anexo", "formato",
    "que", "así", "nacional", "federal", "general", "méxico",
    "personas", "servicios", "enero", "febrero", "marzo", "abril",
    "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
    "noviembre", "diciembre", "año", "años", "día", "días",
}


def limpiar(texto: str) -> str:
    texto = texto.lower()
    texto = re.sub(r"[^a-záéíóúñü\s]", " ", texto)
    return " ".join(p for p in texto.split() if len(p) > 2)


def cargar_documentos(carpeta: Path) -> tuple[list[str], list[str]]:
    nombres, textos = [], []
    for archivo in sorted(carpeta.glob("dof_*.json")):
        datos = json.loads(archivo.read_text(encoding="utf-8"))
        texto = "\n".join(p["texto"] for p in datos.get("paginas", []))
        if texto.strip():
            nombres.append(archivo.stem)
            textos.append(limpiar(texto))
    return nombres, textos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carpeta", type=Path, default=Path("data/procesado"))
    ap.add_argument("--k", type=int, default=6,
                    help="número de temas (defecto 6; silhouette se "
                         "reporta como referencia, no elige: con "
                         "ejemplares que mezclan temas tiende a k=2)")
    ap.add_argument("--palabras", type=int, default=10,
                    help="palabras clave por tema")
    args = ap.parse_args()

    try:
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics import silhouette_score
    except ImportError:
        sys.exit("Falta scikit-learn: pip install scikit-learn")

    nombres, textos = cargar_documentos(args.carpeta)
    if len(nombres) < 3:
        sys.exit(f"Solo hay {len(nombres)} documentos dof_*.json en "
                 f"{args.carpeta}. Recolecta más días primero.")
    print(f"{len(nombres)} documentos")

    # max_df descarta palabras que salen en casi todos los
    # ejemplares (no distinguen temas); sublinear_tf amortigua
    # las palabras repetidas cientos de veces en tablas.
    vectorizador = TfidfVectorizer(stop_words=list(STOPWORDS),
                                   max_features=5000, min_df=2,
                                   max_df=0.7, sublinear_tf=True,
                                   ngram_range=(1, 2))
    X = vectorizador.fit_transform(textos)
    vocabulario = vectorizador.get_feature_names_out()
    print(f"Vocabulario TF-IDF: {len(vocabulario)} términos")

    k = min(args.k, len(nombres))
    # Silhouette como referencia para comparar corridas, no elige k.
    for k_prueba in range(2, min(9, len(nombres))):
        etiquetas_prueba = KMeans(n_clusters=k_prueba, n_init=10,
                                  random_state=42).fit_predict(X)
        if len(set(etiquetas_prueba)) >= 2:
            sil = silhouette_score(X, etiquetas_prueba)
            print(f"  k={k_prueba}: silhouette {sil:.3f}")
    print(f"k usado: {k}")

    modelo = KMeans(n_clusters=k, n_init=10, random_state=42)
    etiquetas = modelo.fit_predict(X)

    # Palabras que definen cada grupo: mayor peso en su centroide.
    palabras_grupo = {}
    for grupo in range(k):
        centroide = modelo.cluster_centers_[grupo]
        indices = centroide.argsort()[::-1][:args.palabras]
        palabras_grupo[grupo] = [vocabulario[i] for i in indices]
        docs = [n for n, e in zip(nombres, etiquetas) if e == grupo]
        print(f"\nTema {grupo} ({len(docs)} documentos): "
              f"{', '.join(palabras_grupo[grupo])}")
        for doc in docs:
            print(f"    {doc}")

    salida = args.carpeta / "temas.csv"
    with salida.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["documento", "tema", "palabras_clave"])
        for nombre, grupo in zip(nombres, etiquetas):
            w.writerow([nombre, grupo,
                        " ".join(palabras_grupo[grupo])])
    print(f"\nGuardado: {salida}")


if __name__ == "__main__":
    main()
