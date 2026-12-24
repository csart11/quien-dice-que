"""Fase 2: limpieza y actores con spaCy.

Lee los JSON de data/procesado/ que dejó la fase 1, corre spaCy
en español sobre el texto de cada documento y extrae entidades:
personas (PER), instituciones (ORG) y lugares (LOC). Normaliza
variantes conocidas (SHCP = Secretaría de Hacienda...) y deja:

- data/procesado/actores.csv: ranking de actores por menciones,
  con tipo y en cuántos documentos aparece cada uno.
- data/procesado/co_menciones.csv: pares de actores que aparecen
  juntos en un mismo documento (base del grafo de co-menciones).

Instalación (una vez):
    pip install spacy
    python -m spacy download es_core_news_lg

Uso:
    python src/actores.py
    python src/actores.py --modelo es_core_news_sm   # modelo chico
    python src/actores.py --top 30
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

# Variantes que spaCy detecta por separado pero son el mismo actor.
# Se agregan conforme aparezcan en los documentos reales.
ALIAS = {
    "SHCP": "Secretaría de Hacienda y Crédito Público",
    "Secretaría de Hacienda": "Secretaría de Hacienda y Crédito Público",
    "SEGOB": "Secretaría de Gobernación",
    "SRE": "Secretaría de Relaciones Exteriores",
    "SEP": "Secretaría de Educación Pública",
    "IMSS": "Instituto Mexicano del Seguro Social",
    "ISSSTE": "Instituto de Seguridad y Servicios Sociales de los Trabajadores del Estado",
    "DOF": "Diario Oficial de la Federación",
    "Diario Oficial": "Diario Oficial de la Federación",
}

TIPOS = {"PER": "persona", "ORG": "institución", "LOC": "lugar"}

# Términos que el NER marca como actores pero no lo son:
# encabezados de tablas financieras y palabras genéricas del DOF.
# En minúsculas; la comparación ignora capitalización.
EXCLUIDOS = {
    "udis", "uma", "moneda", "concepto", "debe haber", "debe", "haber",
    "suma de los estados", "eliminaciones", "acuerdo", "movimientos",
    "operaciones", "intereses", "comisiones", "compensaciones", "deuda",
    "cartera", "beneficios", "estimación", "inversiones", "saldo",
    "crédito", "informe", "ingreso", "costos", "prima", "renta",
    "registro", "instituto", "secretaría", "comisión", "comité",
    "entidades", "federación", "estado", "la ley", "ley", "artículo",
    "decreto", "república", "más", "convocatoria(s", "tel", "c. p",
    "S.A. de C.V", "Centro", "Escudo Nacional"
}

# Fragmentos rotos: entidades que terminan en preposición o artículo.
TERMINACIONES_ROTAS = (" de", " del", " la", " el", " los", " las",
                       " y", " en", " a", " con", " por", " para")


def normalizar(nombre: str) -> str:
    nombre = " ".join(nombre.split()).strip(" .,;:")
    return ALIAS.get(nombre, nombre)


def es_ruido(nombre: str) -> bool:
    bajo = nombre.lower()
    if len(nombre) < 3:                      # "B", "LE", fragmentos
        return True
    if bajo in EXCLUIDOS:
        return True
    if bajo.endswith(TERMINACIONES_ROTAS):   # "Estado de", "Entidad de"
        return True
    if not any(c.isalpha() for c in nombre):  # solo números/símbolos
        return True
    # Encabezados de tabla largos con palabras de contabilidad
    if any(p in bajo for p in ("debe haber", "amortización cartera",
                               "serie r04", "eliminaciones estado")):
        return True
    return False


def fusionar(menciones: Counter, documentos: Counter):
    """Une variantes del mismo actor (Fovissste/FOVISSSTE, mismo
    nombre con distinto tipo) en una sola fila: se queda con la
    grafía y el tipo más frecuentes."""
    por_clave = {}
    for (actor, tipo), n in menciones.items():
        clave = actor.lower()
        fila = por_clave.setdefault(clave, {"grafias": Counter(),
                                            "tipos": Counter(),
                                            "menciones": 0,
                                            "documentos": 0})
        fila["grafias"][actor] += n
        fila["tipos"][tipo] += n
        fila["menciones"] += n
        # Máximo, no suma: las variantes suelen venir del mismo
        # documento y sumar inflaría el conteo.
        fila["documentos"] = max(fila["documentos"],
                                 documentos[(actor, tipo)])
    filas = [(f["grafias"].most_common(1)[0][0],
              f["tipos"].most_common(1)[0][0],
              f["menciones"], f["documentos"])
             for f in por_clave.values()]
    return sorted(filas, key=lambda f: -f[2])


def actores_de_documento(nlp, texto: str) -> Counter:
    """Menciones por (actor, tipo) en un documento.

    El texto se parte en trozos porque spaCy tiene un límite de
    caracteres por documento (1,000,000 por defecto).
    """
    conteo = Counter()
    for inicio in range(0, len(texto), 100_000):
        doc = nlp(texto[inicio:inicio + 100_000])
        for ent in doc.ents:
            if ent.label_ in TIPOS:
                nombre = normalizar(ent.text)
                if not es_ruido(nombre):
                    conteo[(nombre, TIPOS[ent.label_])] += 1
    return conteo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modelo", default="es_core_news_lg",
                    help="modelo de spaCy en español")
    ap.add_argument("--carpeta", type=Path, default=Path("data/procesado"))
    ap.add_argument("--top", type=int, default=20,
                    help="actores a imprimir en el ranking")
    args = ap.parse_args()

    try:
        import spacy
    except ImportError:
        sys.exit("Falta spaCy: pip install spacy")
    try:
        nlp = spacy.load(args.modelo)
    except OSError:
        sys.exit(f"Falta el modelo: python -m spacy download {args.modelo}")

    archivos = [a for a in sorted(args.carpeta.glob("*.json"))]
    if not archivos:
        sys.exit(f"No hay JSON en {args.carpeta}. Corre primero la fase 1.")

    menciones = Counter()       # (actor, tipo) -> menciones totales
    documentos = Counter()      # (actor, tipo) -> documentos donde aparece
    co_menciones = Counter()    # (actor_a, actor_b) -> documentos juntos

    for archivo in archivos:
        datos = json.loads(archivo.read_text(encoding="utf-8"))
        # Fase 1 guarda texto por página; se junta todo el documento.
        texto = "\n".join(p["texto"] for p in datos.get("paginas", []))
        if not texto:
            texto = datos.get("texto", "")
        conteo = actores_de_documento(nlp, texto)
        menciones.update(conteo)
        documentos.update(conteo.keys())
        actores = sorted({actor for actor, _ in conteo})
        co_menciones.update(combinations(actores, 2))
        print(f"{archivo.name}: {sum(conteo.values())} menciones, "
              f"{len(actores)} actores distintos")

    filas = fusionar(menciones, documentos)
    salida = args.carpeta / "actores.csv"
    with salida.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["actor", "tipo", "menciones", "documentos"])
        w.writerows(filas)

    salida_co = args.carpeta / "co_menciones.csv"
    with salida_co.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["actor_a", "actor_b", "documentos_juntos"])
        for (a, b), n in co_menciones.most_common():
            w.writerow([a, b, n])

    print(f"\nTop {args.top} actores:")
    for actor, tipo, n, _ in filas[:args.top]:
        print(f"  {n:>4}  {actor} ({tipo})")
    print(f"\nGuardado: {salida} y {salida_co}")


if __name__ == "__main__":
    main()
