"""Parte cada ejemplar del DOF en sus notas (artículos).

La primera página de cada ejemplar trae el CONTENIDO: dependencia,
título de cada nota y la página donde empieza, con puntos guía
hasta el número de página. Con eso el corte es exacto: cada nota
va de su página inicial a la anterior de la siguiente nota.

Lee los JSON de ejemplares en data/procesado/dof_*.json y guarda
una nota por archivo en data/procesado/notas/, con dependencia,
título, páginas y texto. temas.py, actores.py y compromisos.py
pueden correr sobre esa carpeta con --carpeta data/procesado/notas
(temas.py busca dof_*.json; las notas se nombran igual, con sufijo).

Uso:
    python src/notas.py
    python src/notas.py --carpeta data/procesado
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

# Línea del índice que cierra una entrada: "....  12"
FIN_ENTRADA = re.compile(r"\.{3,}\s*(\d+)\s*$")
# Encabezados de sección/dependencia en mayúsculas
ES_MAYUSCULAS = re.compile(r"^[A-ZÁÉÍÓÚÑ0-9 ,.\-()]+$")


def parsear_indice(paginas: list[dict]) -> list[dict]:
    """Entradas del CONTENIDO: dependencia, título, página inicial."""
    entradas = []
    dependencia = ""
    titulo_partes: list[str] = []
    en_contenido = False

    # El índice vive en las primeras páginas; se revisan hasta 15
    # o hasta que las entradas ya empezaron y se acaban los puntos.
    for pagina in paginas[:15]:
        for linea in pagina["texto"].splitlines():
            linea = " ".join(linea.split())
            if not linea:
                continue
            if "CONTENIDO" in linea.upper() and len(linea) < 30:
                en_contenido = True
                continue
            if not en_contenido:
                continue

            fin = FIN_ENTRADA.search(linea)
            if fin:
                texto = FIN_ENTRADA.sub("", linea).strip()
                if texto:
                    titulo_partes.append(texto)
                titulo = " ".join(titulo_partes).strip()
                if titulo:
                    entradas.append({
                        "dependencia": dependencia,
                        "titulo": titulo,
                        "pagina_inicio": int(fin.group(1)),
                    })
                titulo_partes = []
                continue

            # Dependencia: línea en mayúsculas sin ser el encabezado
            # de sección (PODER EJECUTIVO, etc. también cuentan como
            # contexto, la dependencia real viene después).
            if ES_MAYUSCULAS.match(linea) and len(linea) > 3 \
                    and not linea.startswith("DIARIO OFICIAL"):
                dependencia = linea.title()
                titulo_partes = []
                continue

            titulo_partes.append(linea)

        # Si ya hay entradas y esta página no aportó ninguna nueva
        # con puntos, el índice terminó.
        if entradas and pagina["pagina"] > 1:
            # se sigue un poco más por si el índice abarca 2-3 páginas;
            # el corte real lo hace el rango de páginas de arriba
            pass

    # Quitar entradas repetidas o fuera de orden (ruido del índice)
    limpias = []
    ultima = 0
    for e in entradas:
        if e["pagina_inicio"] >= ultima:
            limpias.append(e)
            ultima = e["pagina_inicio"]
    return limpias


def partir(nombre: str, paginas: list[dict],
           entradas: list[dict]) -> list[dict]:
    total = max(p["pagina"] for p in paginas)
    por_pagina = {p["pagina"]: p["texto"] for p in paginas}
    notas = []
    for i, entrada in enumerate(entradas):
        inicio = entrada["pagina_inicio"]
        fin = (entradas[i + 1]["pagina_inicio"] - 1
               if i + 1 < len(entradas) else total)
        fin = max(fin, inicio)
        texto = "\n".join(por_pagina.get(p, "")
                          for p in range(inicio, fin + 1))
        notas.append({
            "ejemplar": nombre,
            "dependencia": entrada["dependencia"],
            "titulo": entrada["titulo"],
            "pagina_inicio": inicio,
            "pagina_fin": fin,
            "caracteres": len(texto),
            "texto": texto,
            # Mismo formato que la fase 1, para reusar los scripts:
            "paginas": [{"pagina": p, "metodo": "nativo",
                         "caracteres": len(por_pagina.get(p, "")),
                         "texto": por_pagina.get(p, "")}
                        for p in range(inicio, fin + 1)],
        })
    return notas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carpeta", type=Path, default=Path("data/procesado"))
    args = ap.parse_args()

    archivos = sorted(args.carpeta.glob("dof_*.json"))
    if not archivos:
        sys.exit(f"No hay ejemplares dof_*.json en {args.carpeta}.")

    destino = args.carpeta / "notas"
    destino.mkdir(parents=True, exist_ok=True)
    filas = []
    for archivo in archivos:
        datos = json.loads(archivo.read_text(encoding="utf-8"))
        paginas = datos.get("paginas", [])
        entradas = parsear_indice(paginas)
        if not entradas:
            print(f"{archivo.name}: sin índice parseable, salto")
            continue
        notas = partir(archivo.stem, paginas, entradas)
        for i, nota in enumerate(notas, 1):
            nombre_nota = f"{archivo.stem}_nota{i:02d}"
            (destino / f"{nombre_nota}.json").write_text(
                json.dumps(nota, ensure_ascii=False, indent=2),
                encoding="utf-8")
            filas.append({"nota": nombre_nota,
                          "ejemplar": archivo.stem,
                          "dependencia": nota["dependencia"],
                          "titulo": nota["titulo"][:120],
                          "paginas": nota["pagina_fin"]
                          - nota["pagina_inicio"] + 1,
                          "caracteres": nota["caracteres"]})
        print(f"{archivo.name}: {len(notas)} notas")

    if filas:
        resumen = destino / "resumen_notas.csv"
        with resumen.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)
        print(f"\nTotal: {len(filas)} notas en {destino}. "
              f"Resumen: {resumen}")


if __name__ == "__main__":
    main()
