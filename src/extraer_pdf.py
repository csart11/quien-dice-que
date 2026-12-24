"""Fase 1: descargar un PDF oficial y extraer su texto.

Ruta A (PDF digital): texto nativo con pypdf.
Ruta B (PDF escaneado): si una página trae casi nada de texto nativo,
se marca para OCR. El OCR real (Tesseract vía pytesseract + pdf2image)
es opcional y se activa con --ocr; requiere tesseract y poppler
instalados en el sistema.

Uso:
    python src/extraer_pdf.py                 # PDF de ejemplo del DOF
    python src/extraer_pdf.py --url <URL>     # otro PDF
    python src/extraer_pdf.py --ocr           # fuerza OCR en páginas sin texto
    python src/extraer_pdf.py --archivo x.pdf # PDF local
    python src/extraer_pdf.py --nombre dof-23-diciembre
        # guarda data/raw/dof-23-diciembre.pdf y
        # data/procesado/dof-23-diciembre.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

# PDF oficial verificado (DOF, reforma jornada laboral, 40 KB):
URL_EJEMPLO = "https://dof.gob.mx/2026/PRESREP/RCRJL_03032026_VES.pdf"
UMBRAL_TEXTO = 50  # caracteres mínimos para considerar que hay texto nativo


def descargar(url: str, destino: Path, intentos: int = 6) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    # El servidor del DOF a veces corta descargas grandes a la mitad:
    # un PDF incompleto no sirve, se reintenta la descarga completa.
    import http.client
    datos = b""
    ultimo_error = None
    for intento in range(intentos):
        headers = {"User-Agent": "quien-dice-que/0.1"}
        if datos:  # reanudar donde se cortó, no empezar de cero
            headers["Range"] = f"bytes={len(datos)}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if datos and r.status != 206:
                    datos = b""  # el servidor ignoró el Range
                datos += r.read()
            break
        except http.client.IncompleteRead as e:
            datos += e.partial
            ultimo_error = e
            time.sleep(2 * (intento + 1))
        except Exception as e:
            ultimo_error = e
            time.sleep(2 * (intento + 1))
    else:
        raise ultimo_error
    if not datos.startswith(b"%PDF"):
        raise ValueError(f"La URL no devolvió un PDF: {url}")
    destino.write_bytes(datos)
    return destino


def texto_nativo(ruta_pdf: Path) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError:
        sys.exit("Falta pypdf: pip install -r requirements.txt")
    lector = PdfReader(str(ruta_pdf))
    return [(p.extract_text() or "") for p in lector.pages]


def ocr_paginas(ruta_pdf: Path, paginas: list[int]) -> dict[int, str]:
    """OCR solo de las páginas pedidas (índices 0-based)."""
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError:
        sys.exit("Para OCR: pip install pytesseract pdf2image "
                 "y tesseract-ocr + poppler en el sistema.")
    resultado = {}
    for i in paginas:
        imagenes = convert_from_path(str(ruta_pdf), dpi=300,
                                     first_page=i + 1, last_page=i + 1)
        resultado[i] = pytesseract.image_to_string(imagenes[0], lang="spa")
    return resultado


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=URL_EJEMPLO)
    ap.add_argument("--archivo", type=Path, help="PDF local en vez de descargar")
    ap.add_argument("--ocr", action="store_true",
                    help="aplicar OCR a páginas sin texto nativo")
    ap.add_argument("--nombre", default="ejemplo",
                    help="nombre base: guarda data/raw/<nombre>.pdf y "
                         "data/procesado/<nombre>.json")
    ap.add_argument("--salida", type=Path, default=None,
                    help="ruta del JSON (por defecto data/procesado/<nombre>.json)")
    args = ap.parse_args()
    if args.salida is None:
        args.salida = Path(f"data/procesado/{args.nombre}.json")

    t0 = time.time()
    ruta = args.archivo or descargar(args.url, Path(f"data/raw/{args.nombre}.pdf"))
    paginas = texto_nativo(ruta)
    sin_texto = [i for i, t in enumerate(paginas) if len(t.strip()) < UMBRAL_TEXTO]

    metodo = ["nativo"] * len(paginas)
    if sin_texto and args.ocr:
        for i, texto in ocr_paginas(ruta, sin_texto).items():
            paginas[i], metodo[i] = texto, "ocr"
    elif sin_texto:
        for i in sin_texto:
            metodo[i] = "sin_texto (candidata a OCR, usa --ocr)"

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps({
        "fuente": str(ruta), "url": None if args.archivo else args.url,
        "paginas": [{"pagina": i + 1, "metodo": metodo[i],
                     "caracteres": len(t), "texto": t}
                    for i, t in enumerate(paginas)],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{ruta}: {len(paginas)} páginas, "
          f"{sum(len(t) for t in paginas)} caracteres, "
          f"{len(sin_texto)} sin texto nativo, {time.time() - t0:.1f}s")
    print(f"Salida: {args.salida}")
    if paginas:
        print("--- primera página (300 caracteres) ---")
        print(paginas[0][:300].replace("\n", " "))


if __name__ == "__main__":
    main()
