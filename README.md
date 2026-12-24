# Quién dice qué — Who Says What

Document intelligence over Mexico's Diario Oficial de la Federación (DOF):
collect official gazette PDFs, split them into individual notes, extract
actors, topics and stated commitments, classify notes by issuing agency, and
query the archive semantically — always with the source citation attached.

**Status: phases 1–4 (first half) working.** Ingestion, note splitting, NER,
topic clustering, commitment extraction, a supervised agency classifier and
FAISS semantic search all run end to end on real DOF data. RAG answer
generation and serving (FastAPI/Docker) are next.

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
7. **Semantic search** (`buscador.py`) — 384-dim sentence-transformer
   embeddings indexed in FAISS (normalized vectors, so inner product =
   cosine similarity). Results always print similarity, agency, title,
   source document and pages.

## Results so far (December 2026)

- **Collection:** one run gathered 45 DOF issues — 10,380 pages, ~40M
  characters. Only 239 pages (2.3%) lack native text and are OCR candidates.
- **Corpus:** issues split into **961 individual notes**.
- **Actors:** on a 9-issue sample, 16,299 actors and 60,530 mentions after
  cleaning filters.
- **Topics:** at k=12 both methods produce readable themes (Banxico/finance,
  agrarian/Tren Maya, religious associations, Secretaría de las Mujeres,
  judicial edicts, gasoline stimuli, public tenders…). Embeddings reached
  silhouette 0.177 — a technical tie with the cheap TF-IDF baseline
  (0.166 at k=8, rising with k). Embeddings separate by meaning; TF-IDF by
  exact vocabulary (it kept gasoline as its own topic; embeddings merged it).
- **Commitments:** 12,718 pattern hits across 53 documents — 9,826 generic
  obligations, 2,028 deadlines, 628 entries into force, 1,272 with a date in
  the same sentence. Precision on a hand-checked sample is not measured yet.
- **Agency classifier:** TF-IDF + logistic regression on 844 notes across 27
  agencies (≥10 notes each), stratified 75/25 split: **accuracy 0.976, macro
  F1 0.952**, 5 errors in 211 test notes. This number is **inflated by label
  leakage** — notes name their own issuing agency in the text. The honest
  experiment (strip agency names, then compare against BETO) is pending, and
  the leakage is documented rather than hidden.
- **Semantic search:** "precios de gasolina" correctly retrieves Hacienda's
  weekly gasoline-stimulus agreements (~0.58 similarity) even though the
  titles never say "precios". "¿Cuál es la inflación de noviembre?" retrieves
  unrelated notes up to 0.601 — inflation is published by INEGI, not the DOF,
  so the archive simply has no answer. Lesson: a similarity threshold alone
  does not separate hits from misses; coherence among the top-5 results is
  the better signal. That finding shapes the RAG design.

## Quickstart

```bash
pip install -r requirements.txt
python -m spacy download es_core_news_lg
python src/recolectar.py --dias 7
python src/notas.py
python src/actores.py
python src/temas.py --carpeta data/procesado/notas --k 12
python src/temas_embeddings.py --k 12
python src/compromisos.py
python src/clasificador.py
python src/buscador.py "precios de gasolina" --top 5
```

The first `buscador.py` run embeds the notes and builds the FAISS index in
`data/indice/`; later runs load it and answer immediately. Use
`--reconstruir` after collecting more days. OCR additionally needs
`tesseract-ocr` (Spanish data) and `poppler` installed on the system.

## Roadmap

- RAG answers with citations over the semantic index (LLM choice open:
  free API vs. small local model), with an explicit "not in the archive"
  path based on top-k coherence.
- No-leakage classifier rerun + BETO comparison.
- OCR validated on the 239 textless pages.
- Hand-checked precision sample for commitment extraction.
- FastAPI + Docker serving, public demo on Hugging Face Spaces.
- Cross-check presidential morning-conference announcements against what
  later appears in the DOF.

## Data sources

- Diario Oficial de la Federación — https://dof.gob.mx/ (public official
  gazette; decrees are public acts).

Raw documents are not committed to this repo; the pipeline re-downloads
them from the official source.
