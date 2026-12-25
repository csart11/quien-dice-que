# Quién dice qué — API del DOF
# Construir:  docker build -t quien-dice-que .
# Correr:     docker run -p 8000:8000 -e GROQ_API_KEY=... \
#               -v ${PWD}/data/indice:/app/data/indice quien-dice-que
# El índice FAISS se monta como volumen: es dato generado,
# no va en la imagen ni en git.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
