"""Fase 4, segunda mitad: RAG con citas sobre el DOF.

Recupera las notas más parecidas a la pregunta con el índice
FAISS de buscador.py y le pide a un LLM que responda SOLO con
esas fuentes, citando documento y páginas. Si las fuentes no
alcanzan, la respuesta correcta es decirlo: sin cita no hay
respuesta.

Proveedor por variable de entorno (llave gratis en ambos):
    GROQ_API_KEY    -> Groq (console.groq.com)
    GEMINI_API_KEY  -> Gemini (aistudio.google.com)
La llave nunca va en el código ni en el repo.

Uso:
    python src/preguntar.py "qué se publicó sobre aguacate"
    python src/preguntar.py "estímulos a gasolinas" --top 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from buscador import MODELO, buscar

INSTRUCCION = """Eres un asistente que responde preguntas sobre el \
Diario Oficial de la Federación usando SOLO las fuentes que te doy.

Reglas:
- Responde en español, breve y directo.
- Cada afirmación lleva su cita entre corchetes con el número de \
fuente, por ejemplo [1] o [2][3].
- Si las fuentes tratan el tema pero no traen el dato exacto \
que se pide, dilo y resume lo que sí traen, con citas. \
Ejemplo: si preguntan precios y las fuentes son estímulos \
fiscales a gasolinas, responde que las fuentes no dan precios \
al público pero sí los montos de estímulos, y resume eso.
- Solo si las fuentes no tienen relación con la pregunta, di \
exactamente: "Eso no aparece en las fuentes recuperadas del \
archivo." No completes con conocimiento propio.
- No inventes fechas, montos ni dependencias que no estén en las fuentes.
"""


def recuperar(pregunta: str, carpeta_indice: Path, top: int):
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
        from sklearn.preprocessing import normalize
    except ImportError:
        sys.exit("Falta: pip install sentence-transformers faiss-cpu")

    ruta_indice = carpeta_indice / "notas.faiss"
    if not ruta_indice.exists():
        sys.exit("No hay índice. Corre primero buscador.py una vez.")
    indice = faiss.read_index(str(ruta_indice))
    fragmentos = json.loads((carpeta_indice / "notas.json")
                            .read_text(encoding="utf-8"))
    modelo = SentenceTransformer(MODELO)
    return buscar(indice, fragmentos, modelo, pregunta, top), fragmentos


def _contexto(nota: dict, fragmentos: list | None) -> str:
    """Recuperación padre-hijo: se busca por fragmento, pero al
    LLM se le pasa la nota completa reconstruida desde sus
    fragmentos. Si la nota es gigante, una ventana amplia
    alrededor del fragmento que coincidió."""
    if not fragmentos:
        return nota["extracto"]
    propios = [f for f in fragmentos
               if f["documento"] == nota["documento"]]
    if not propios:
        return nota["extracto"]
    # Siempre ventana: dos fragmentos antes y dos después del
    # que coincidió. La capa gratis de Groq limita a 8,000
    # tokens por minuto y la nota completa se pasa.
    idx = next((i for i, f in enumerate(propios)
                if f["extracto"] == nota["extracto"]), None)
    if idx is None:
        return nota["extracto"]
    vecinos = propios[max(0, idx - 2):idx + 3]
    return "\n".join(f.get("texto", f["extracto"]) for f in vecinos)


def armar_prompt(pregunta: str, fuentes: list,
                 fragmentos: list | None = None) -> str:
    bloques = []
    for i, (similitud, nota) in enumerate(fuentes, start=1):
        bloques.append(
            f"[{i}] {nota['dependencia']} — {nota['titulo']}\n"
            f"Documento: {nota['documento']}, páginas "
            f"{nota['pagina_inicio']}-{nota['pagina_fin']} "
            f"(similitud {similitud:.3f})\n"
            f"Texto: {_contexto(nota, fragmentos)}")
    return ("Fuentes:\n\n" + "\n\n".join(bloques) +
            f"\n\nPregunta: {pregunta}")


def llamar_llm(prompt: str) -> str:
    """Groq si hay GROQ_API_KEY, si no Gemini. Ambos gratis."""
    if os.environ.get("GROQ_API_KEY"):
        try:
            from groq import Groq
        except ImportError:
            sys.exit("Falta: pip install groq")
        cliente = Groq()
        respuesta = cliente.chat.completions.create(
            model=os.environ.get("GROQ_MODELO", "openai/gpt-oss-120b"),
            messages=[{"role": "system", "content": INSTRUCCION},
                      {"role": "user", "content": prompt}],
            temperature=0,
            seed=42)
        return respuesta.choices[0].message.content

    if os.environ.get("GEMINI_API_KEY"):
        try:
            from google import genai
        except ImportError:
            sys.exit("Falta: pip install google-genai")
        cliente = genai.Client()
        respuesta = cliente.models.generate_content(
            model=os.environ.get("GEMINI_MODELO", "gemini-2.5-flash"),
            contents=INSTRUCCION + "\n\n" + prompt)
        return respuesta.text

    sys.exit("Sin llave: define GROQ_API_KEY o GEMINI_API_KEY "
             "como variable de entorno.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pregunta")
    ap.add_argument("--indice", type=Path, default=Path("data/indice"))
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    fuentes, fragmentos = recuperar(args.pregunta, args.indice,
                                    args.top)
    prompt = armar_prompt(args.pregunta, fuentes, fragmentos)
    respuesta = llamar_llm(prompt)
    # El LLM no es determinista ni con temperature=0 y seed:
    # a veces se niega aunque las fuentes sí tratan el tema.
    # Si se niega pero la mejor fuente es muy parecida, se
    # reintenta una vez recordándole la regla.
    if ("no aparece en las fuentes" in respuesta
            and fuentes and fuentes[0][0] > 0.6):
        respuesta = llamar_llm(
            prompt + "\n\nNota: las fuentes recuperadas sí tratan "
            "el tema de la pregunta. No te niegues: di qué dato "
            "exacto falta, si falta, y resume lo que las fuentes "
            "sí contienen, con citas.")

    print(f"\nPregunta: {args.pregunta}\n")
    print(respuesta)
    print("\nFuentes:")
    for i, (similitud, nota) in enumerate(fuentes, start=1):
        print(f"[{i}] {nota['dependencia']} — {nota['titulo']}")
        print(f"    {nota['documento']}, páginas "
              f"{nota['pagina_inicio']}-{nota['pagina_fin']} "
              f"(similitud {similitud:.3f})")


if __name__ == "__main__":
    main()
