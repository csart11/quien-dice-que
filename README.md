# Quién dice qué — Who Says What

Document intelligence over Mexico's Diario Oficial de la Federación (DOF):
collect official gazette PDFs, split them into individual notes, extract
actors, topics and stated commitments, classify notes by issuing agency, and
query the archive semantically — always with the source citation attached.

**Status: phases 1–5 working.** Ingestion, note splitting, NER, topic
clustering, commitment extraction, a supervised agency classifier, hybrid
semantic search and RAG answers with citations all run end to end on real
DOF data, and the search/RAG layer is served by a local FastAPI app
(`src/api.py`, verified locally; a `Dockerfile` is included) and by a
public demo: https://huggingface.co/spaces/cesart11/quien-dice-que

## Why

Mexican officialdom publishes everything and indexes almost nothing. The DOF
is the authoritative record of decrees, agreements and notices, but answering
"who published what, about which topic, with which deadline?" means reading
hundreds of pages by hand. This project turns that archive into a structured,
queryable record. The design rule throughout: **no citation, no answer** —
every result carries its agency, title, document and pages.

## Pipeline

1. **Ingestion** (`recolectar.py`, `extraer_pdf.py`) — date-based collector
   for the morning/evening DOF editions (MAT/VES), PDF-only by design.
   Downloads retry and resume, since the DOF server cuts large files.
   Native-text extraction with pypdf; pages without native text are flagged
   as OCR candidates (Tesseract fallback path exists, not yet validated
   end to end).
2. **Note splitting** (`notas.py`) — each gazette issue is split into its
   individual notes/articles using the DOF table of contents (agency, title,
   starting page). Whole issues mix too many topics to cluster or search
   cleanly; notes are the unit everything downstream works on.
3. **Actors** (`actores.py`) — spaCy (`es_core_news_lg`) NER with cleaning
   filters: exclusion list, broken-fragment removal and variant merging, so
   financial-table headers (UDIS, UMA…) don't drown the real actors.
4. **Topics** (`temas.py`, `temas_embeddings.py`) — two unsupervised views of
   the same notes: TF-IDF + KMeans and dense sentence embeddings + KMeans,
   compared head to head.
5. **Commitments** (`compromisos.py`) — pattern-based extraction of
   obligations, entry-into-force clauses and deadlines, flagging those with
   a date in the same sentence.
6. **Agency classifier** (`clasificador.py`) — supervised TF-IDF + logistic
   regression predicting which agency issued a note.
7. **Hybrid search** (`buscador.py`) — notes are split into 1,000-character
   chunks (200 overlap), each chunk embedded with a multilingual
   sentence-transformer (384-dim, normalized, so FAISS inner product =
   cosine similarity). Ranking combines semantic similarity with literal
   keyword matching (50/50, stopwords filtered), then deduplicates by note.
   Results always print score, agency, title, source document and pages.
8. **RAG answers** (`preguntar.py`) — the top sources go to an LLM (free
   API tier: Groq or Gemini, key via environment variable) under strict
   rules: answer only from the sources, cite every claim, say what is
   missing instead of inventing, and refuse only when the sources are
   unrelated to the question. A guard retries once when the model refuses
   despite a high-scoring top source (> 0.6), since the provider does not
   guarantee deterministic output even at temperature 0 with a fixed seed.
9. **Serving** (`api.py`) — FastAPI app reusing the search and RAG layers,
   with `/salud`, `/buscar` and `/preguntar` endpoints returning JSON with
   the answer and its sources. The embedding model and FAISS index load
   once at startup instead of on every request. Interactive docs are
   generated automatically at `/docs`. A `Dockerfile` packages the API;
   the index is mounted as a volume, not baked into the image.

## Results so far (December 2026)

- **Collection:** one run gathered 45 DOF issues — 10,380 pages, ~40M
  characters. Only 239 pages (2.3%) lack native text and are OCR candidates.
- **Corpus:** issues split into **961 individual notes**.
- **Actors:** on a 9-issue sample, 16,299 actors and 60,530 mentions after
  cleaning filters.
- **Topics:** at k=12 both methods produce readable themes (Banxico/finance,
  agrarian/Tren Maya, religious associations, Secretaría de las Mujeres,
  judicial edicts, gasoline stimuli, public tenders…). Note-opening
  embeddings reached silhouette 0.177 — a technical tie with the cheap
  TF-IDF baseline (0.166 at k=8, rising with k). Chunk-averaged embeddings
  (`temas_embeddings.py --fragmentos`, one vector per note averaged over
  its 62,323 chunks) improved it to **0.196** and brought gasoline back as
  its own topic, at the cost of 52 minutes of CPU embedding versus seconds
  for the opening-only version.
- **Commitments:** 12,718 pattern hits across 53 documents — 9,826 generic
  obligations, 2,028 deadlines, 628 entries into force, 1,272 with a date in
  the same sentence. Precision on a hand-checked sample is not measured yet.
- **Agency classifier:** TF-IDF + logistic regression on 844 notes across 27
  agencies (≥10 notes each), stratified 75/25 split: accuracy 0.976, macro
  F1 0.952. That number is **inflated by label leakage** — notes name their
  own issuing agency in the text. Stripping agency names and acronyms
  (`--sin-fuga`) gives the honest baseline: **accuracy 0.934, macro F1
  0.888**, 14 errors, mostly thematic neighbors (Agriculture vs. Agrarian
  Development, Supreme Court vs. Judicial Administration). Content alone
  identifies the agency; the name was help, not a crutch. BETO has to beat
  0.934.
- **Search, three failures fixed by testing:** (1) One vector per note
  (title + first 1,500 chars) missed an existing avocado note — every DOF
  note opens with the same legal boilerplate, which drowned the topic.
  Chunking fixed it. (2) Pure semantic ranking let giant notes (a 421-page
  job-posting annex) flood results; hybrid keyword+semantic ranking fixed
  it — after fixing the keyword signal itself, which first counted
  "publicó"→"público", a word present in half the gazette, and then needed
  its weight raised from 30% to 50% before a literal "aguacate" mention
  could outrank diffuse semantic similarity. (3) A similarity threshold
  alone does not separate hits from misses (real gasoline hits ~0.58, a
  false inflation hit 0.60); top-5 coherence is the better signal. The
  index holds **62,323 chunks** from 961 notes.
- **RAG:** answers with citations for avocado regulations, November
  inflation (INEGI does publish the CPI in the DOF — monthly +0.78%,
  found only after chunking) and gasoline (sources carry stimulus amounts,
  not pump prices, and the answer says so instead of inventing prices).
- **API:** `/buscar` and `/preguntar` verified locally through the
  interactive `/docs` page; model and index load once at startup.

## Quickstart

```
pip install -r requirements.txt
python -m spacy download es_core_news_lg
python src/recolectar.py --dias 7
python src/notas.py
python src/actores.py
python src/temas.py --carpeta data/procesado/notas --k 12
python src/temas_embeddings.py --k 12
python src/compromisos.py
python src/clasificador.py --sin-fuga
python src/buscador.py "qué se publicó sobre aguacate" --top 5

# RAG: free key from console.groq.com or aistudio.google.com
export GROQ_API_KEY=...
python src/preguntar.py "precios de gasolina"

# API (same terminal, so the key is visible to it)
uvicorn src.api:app --reload
# then open http://127.0.0.1:8000/docs
```

The first `buscador.py` run embeds the notes and builds the FAISS index in `data/indice/`; later runs load it and answer immediately. Use `--reconstruir` after
collecting more days. OCR additionally needs `tesseract-ocr` (Spanish data) and `poppler` installed on the system.

## Roadmap

- BETO comparison against the 0.934 no-leakage baseline.
- OCR validated on the 239 textless pages.
- Hand-checked precision sample for commitment extraction.
- Cross-check presidential morning-conference announcements against what
  later appears in the DOF.

## Data sources

- Diario Oficial de la Federación — https://dof.gob.mx/ (public official
  gazette; decrees are public acts).

Raw documents are not committed to this repo; the pipeline re-downloads
them from the official source.
