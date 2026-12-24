"""Fase 3: compromisos y fechas clave, con patrones.

Busca en el texto de cada ejemplar las frases donde el DOF crea
obligaciones o fija fechas:

- entrada en vigor: "entrará en vigor", "entra en vigor"...
- plazos: "a más tardar", "dentro de los N días", "en un plazo de"
- obligaciones: "deberá", "deberán", "se compromete", "queda obligado"
- publicación: "publíquese", "dado en ... a ... de ..."

Para cada hallazgo guarda documento, página, tipo, la oración
completa y la fecha mencionada si la hay cerca. Deja
data/procesado/compromisos.csv.

Es la versión con reglas; el clasificador viene después, cuando
haya ejemplos etiquetados a mano para medir precisión.

Uso:
    python src/compromisos.py
    python src/compromisos.py --tipo vigor
    python src/compromisos.py --top 30
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

MESES = ("enero|febrero|marzo|abril|mayo|junio|julio|agosto|"
         "septiembre|octubre|noviembre|diciembre")

PATRONES = {
    "vigor": re.compile(
        r"entrar[aá]n? en vigor|entra en vigor|entran en vigor|"
        r"comenzar[aá] a regir|surtir[aá] efectos", re.IGNORECASE),
    "plazo": re.compile(
        r"a m[aá]s tardar|dentro de (?:los|las|un|una) \w+ "
        r"(?:d[ií]as|meses|a[ñn]os)|en un plazo de|plazo de \w+ "
        r"(?:d[ií]as|meses|a[ñn]os)|a partir del? (?:d[ií]a|fecha)",
        re.IGNORECASE),
    "obligacion": re.compile(
        r"deber[aá]n?\b|se compromete|queda(?:n)? obligado|"
        r"estar[aá]n? obligados?|tendr[aá]n? que|habr[aá] de",
        re.IGNORECASE),
    "publicacion": re.compile(
        r"publ[ií]quese|dado en [^.]{0,80} a \d+ de", re.IGNORECASE),
}

FECHA = re.compile(
    rf"\b(\d{{1,2}}) de ({MESES}) de (\d{{4}})\b|"
    rf"\b({MESES}) de (\d{{4}})\b", re.IGNORECASE)


def oraciones(texto: str) -> list[str]:
    """Parte en oraciones de forma simple y junta líneas cortadas
    por el PDF (saltos de línea a mitad de frase)."""
    texto = re.sub(r"-\n", "", texto)          # palabras partidas
    texto = re.sub(r"\s+", " ", texto)
    partes = re.split(r"(?<=[.;])\s+(?=[A-ZÁÉÍÓÚÑ0-9\"“])", texto)
    return [p.strip() for p in partes if len(p.strip()) > 20]


def buscar_en_documento(nombre: str, paginas: list[dict]) -> list[dict]:
    hallazgos = []
    for pagina in paginas:
        for oracion in oraciones(pagina["texto"]):
            for tipo, patron in PATRONES.items():
                if patron.search(oracion):
                    fecha = FECHA.search(oracion)
                    hallazgos.append({
                        "documento": nombre,
                        "pagina": pagina["pagina"],
                        "tipo": tipo,
                        "fecha_mencionada": fecha.group(0) if fecha else "",
                        "oracion": oracion[:500],
                    })
                    break  # un tipo por oración, el primero que aplique
    return hallazgos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carpeta", type=Path, default=Path("data/procesado"))
    ap.add_argument("--tipo", choices=list(PATRONES), default=None,
                    help="solo un tipo de compromiso")
    ap.add_argument("--top", type=int, default=20,
                    help="ejemplos a imprimir")
    args = ap.parse_args()

    archivos = sorted(args.carpeta.glob("dof_*.json"))
    if not archivos:
        sys.exit(f"No hay documentos dof_*.json en {args.carpeta}.")

    todos = []
    for archivo in archivos:
        datos = json.loads(archivo.read_text(encoding="utf-8"))
        hallazgos = buscar_en_documento(archivo.stem,
                                        datos.get("paginas", []))
        todos.extend(hallazgos)
        print(f"{archivo.name}: {len(hallazgos)} compromisos")

    if args.tipo:
        todos = [h for h in todos if h["tipo"] == args.tipo]

    salida = args.carpeta / "compromisos.csv"
    with salida.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["documento", "pagina", "tipo",
                                          "fecha_mencionada", "oracion"])
        w.writeheader()
        w.writerows(todos)

    conteo = Counter(h["tipo"] for h in todos)
    con_fecha = sum(1 for h in todos if h["fecha_mencionada"])
    print(f"\nTotal: {len(todos)} compromisos en {len(archivos)} "
          f"documentos; {con_fecha} con fecha mencionada.")
    for tipo, n in conteo.most_common():
        print(f"  {tipo}: {n}")

    print(f"\nEjemplos (con fecha primero):")
    ejemplos = sorted(todos, key=lambda h: not h["fecha_mencionada"])
    for h in ejemplos[:args.top]:
        print(f"  [{h['tipo']}] {h['documento']} p.{h['pagina']}: "
              f"{h['oracion'][:200]}")
    print(f"\nGuardado: {salida}")


if __name__ == "__main__":
    main()
