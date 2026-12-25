"""Fase 5: API FastAPI sobre el buscador y el RAG.

El modelo de embeddings y el índice FAISS se cargan una vez al
arrancar, no en cada petición: esa es la ventaja contra los
scripts de consola.

Instalación:
    pip install fastapi uvicorn

Uso:
    uvicorn src.api:app --reload
    # documentación interactiva: http://127.0.0.1:8000/docs
    # GET /buscar?q=aguacate
    # GET /preguntar?q=precios+de+gasolina

La llave del LLM va en variable de entorno (GROQ_API_KEY o
GEMINI_API_KEY), igual que en preguntar.py.
"""
from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, HTTPException, Query

from buscador import MODELO, buscar
from preguntar import armar_prompt, llamar_llm

CARPETA_INDICE = Path("data/indice")
estado: dict = {}


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    import faiss
    from sentence_transformers import SentenceTransformer

    ruta_indice = CARPETA_INDICE / "notas.faiss"
    if not ruta_indice.exists():
        raise RuntimeError(
            "No hay índice. Corre primero: "
            "python src/buscador.py --reconstruir \"aguacate\"")
    estado["indice"] = faiss.read_index(str(ruta_indice))
    estado["fragmentos"] = json.loads(
        (CARPETA_INDICE / "notas.json").read_text(encoding="utf-8"))
    estado["modelo"] = SentenceTransformer(MODELO)
    print(f"API lista: {len(estado['fragmentos'])} fragmentos")
    yield
    estado.clear()


app = FastAPI(title="Quién dice qué — DOF",
              description="Buscador híbrido y RAG con citas sobre "
                          "el Diario Oficial de la Federación.",
              lifespan=ciclo_de_vida)


def _fuente(puntaje: float, nota: dict) -> dict:
    return {
        "puntaje": round(puntaje, 3),
        "dependencia": nota["dependencia"],
        "titulo": nota["titulo"],
        "documento": nota["documento"],
        "paginas": f"{nota['pagina_inicio']}-{nota['pagina_fin']}",
        "extracto": nota["extracto"],
    }


@app.get("/salud")
def salud():
    return {"ok": True,
            "fragmentos": len(estado.get("fragmentos", []))}


@app.get("/buscar")
def buscar_endpoint(q: str = Query(..., min_length=2),
                    top: int = Query(5, ge=1, le=20)):
    resultados = buscar(estado["indice"], estado["fragmentos"],
                        estado["modelo"], q, top)
    return {"pregunta": q,
            "fuentes": [_fuente(p, n) for p, n in resultados]}


@app.get("/preguntar")
def preguntar_endpoint(q: str = Query(..., min_length=2),
                       top: int = Query(5, ge=1, le=10)):
    fuentes = buscar(estado["indice"], estado["fragmentos"],
                     estado["modelo"], q, top)
    prompt = armar_prompt(q, fuentes, estado["fragmentos"])
    try:
        respuesta = llamar_llm(prompt)
    except SystemExit as e:
        raise HTTPException(status_code=503, detail=str(e))
    # Misma guarda que en consola: si el LLM se niega pero la
    # mejor fuente es muy parecida, reintentar una vez.
    if ("no aparece en las fuentes" in respuesta
            and fuentes and fuentes[0][0] > 0.6):
        respuesta = llamar_llm(
            prompt + "\n\nNota: las fuentes recuperadas sí tratan "
            "el tema de la pregunta. No te niegues: di qué dato "
            "exacto falta, si falta, y resume lo que las fuentes "
            "sí contienen, con citas.")
    return {"pregunta": q, "respuesta": respuesta,
            "fuentes": [_fuente(p, n) for p, n in fuentes]}
