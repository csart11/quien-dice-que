"""Fase 1: recolectar ejemplares del DOF por fecha, solo PDFs.

El ejemplar completo de cada día sigue un patrón predecible:
    https://dof.gob.mx/abrirPDF.php?archivo=DDMMAAAA-MAT.pdf&anio=AAAA&repo=
    https://dof.gob.mx/abrirPDF.php?archivo=DDMMAAAA-VES.pdf&anio=AAAA&repo=
MAT = edición matutina, VES = vespertina (no todos los días hay VES,
ni ejemplar en fines de semana y feriados: esos se saltan).

Por cada ejemplar hace lo mismo que extraer_pdf.py: descarga el PDF
a data/raw/, extrae el texto nativo, marca páginas candidatas a OCR
y guarda data/procesado/<nombre>.json. Al final deja
data/procesado/resumen_recoleccion.csv con páginas, caracteres,
páginas sin texto y tiempo por documento.

Uso:
    python src/recolectar.py                  # hoy
    python src/recolectar.py --dias 7         # últimos 7 días
    python src/recolectar.py --desde 2026-12-01 --hasta 2026-12-23
    python src/recolectar.py --dias 30 --ocr  # OCR donde haga falta
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from extraer_pdf import UMBRAL_TEXTO, descargar, ocr_paginas, texto_nativo

PAUSA = 2.0  # segundos entre descargas: no martillar el servidor
EDICIONES = ("MAT", "VES")


def url_ejemplar(dia: date, edicion: str) -> str:
    archivo = f"{dia:%d%m%Y}-{edicion}.pdf"
    return (f"https://dof.gob.mx/abrirPDF.php?archivo={archivo}"
            f"&anio={dia.year}&repo=")


def procesar(nombre: str, url: str, usar_ocr: bool) -> dict:
    """Una vuelta del bucle: lo mismo que extraer_pdf.py, para un PDF."""
    t0 = time.time()
    ruta_pdf = descargar(url, Path(f"data/raw/{nombre}.pdf"))
    paginas = texto_nativo(ruta_pdf)
    sin_texto = [i for i, t in enumerate(paginas)
                 if len(t.strip()) < UMBRAL_TEXTO]

    metodo = ["nativo"] * len(paginas)
    if sin_texto and usar_ocr:
        for i, texto in ocr_paginas(ruta_pdf, sin_texto).items():
            paginas[i], metodo[i] = texto, "ocr"
    elif sin_texto:
        for i in sin_texto:
            metodo[i] = "sin_texto (candidata a OCR, usa --ocr)"

    salida = Path(f"data/procesado/{nombre}.json")
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps({
        "fuente": str(ruta_pdf), "url": url,
        "paginas": [{"pagina": i + 1, "metodo": metodo[i],
                     "caracteres": len(t), "texto": t}
                    for i, t in enumerate(paginas)],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"documento": nombre, "paginas": len(paginas),
            "caracteres": sum(len(t) for t in paginas),
            "paginas_sin_texto": len(sin_texto),
            "segundos": round(time.time() - t0, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dias", type=int, default=1,
                    help="últimos N días contando hoy (defecto 1)")
    ap.add_argument("--desde", type=date.fromisoformat,
                    help="fecha inicial AAAA-MM-DD (manda sobre --dias)")
    ap.add_argument("--hasta", type=date.fromisoformat, default=date.today())
    ap.add_argument("--ocr", action="store_true",
                    help="aplicar OCR a páginas sin texto nativo")
    ap.add_argument("--pausa", type=float, default=PAUSA,
                    help="segundos entre descargas")
    args = ap.parse_args()

    desde = args.desde or (args.hasta - timedelta(days=args.dias - 1))
    filas = []
    dia = args.hasta
    while dia >= desde:
        for edicion in EDICIONES:
            nombre = f"dof_{dia.isoformat()}_{edicion.lower()}"
            if Path(f"data/procesado/{nombre}.json").exists():
                print(f"  {nombre}: ya existe, salto")
                continue
            try:
                fila = procesar(nombre, url_ejemplar(dia, edicion), args.ocr)
            except Exception as e:
                # Sin ejemplar ese día/edición, o el servidor falló:
                # se anota y se sigue con el siguiente.
                print(f"  {nombre}: no disponible ({e})")
                continue
            filas.append(fila)
            print(f"  {nombre}: {fila['paginas']} páginas, "
                  f"{fila['caracteres']} caracteres, "
                  f"{fila['paginas_sin_texto']} sin texto, "
                  f"{fila['segundos']}s")
            time.sleep(args.pausa)
        dia -= timedelta(days=1)

    if filas:
        resumen = Path("data/procesado/resumen_recoleccion.csv")
        with resumen.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)
        print(f"\nRecolectados {len(filas)} ejemplares. Resumen: {resumen}")
    else:
        print("\nNada nuevo que recolectar en ese rango.")


if __name__ == "__main__":
    main()
