# Quién dice qué — Who Says What

Document intelligence over official Mexican sources: extract actors,
topics and stated commitments from Diario Oficial de la Federación (DOF)
PDFs and presidential press-conference transcripts, then query the
archive semantically.

## Why

Mexican officialdom publishes everything and indexes almost nothing.
This project turns DOF decrees and morning-conference transcripts into a
structured, queryable record: who announced what, about which topic,
with which commitment — and whether it later appeared in the DOF.

## Pipeline (planned)

1. **Ingestion** — DOF PDFs (native text or OCR with Tesseract) and
   stenographic transcripts from gob.mx. *(Phase 1: this repo)*
2. **Cleaning & NLP** — spaCy (`es_core_news_lg`) + NLTK: tokenization,
   lemmatization, stopwords.
3. **Extraction** — NER (people, institutions, places), topic
   classification (scikit-learn baseline, then BETO fine-tuning),
   commitment/stance detection.
4. **Semantic search / RAG** — sentence embeddings + vector store;
   ask the archive questions, answers cite source documents.
5. **Serving** — FastAPI microservice + Streamlit dashboard, Docker.

## Evaluation

Hand-labeled sample (200 paragraphs): extraction precision, NER F1,
topic-classification F1, end-to-end latency per document. No metric is
reported without the labeled sample behind it.

## Quickstart

```bash
pip install -r requirements.txt
python src/extraer_pdf.py            # downloads a sample DOF decree
python src/extraer_pdf.py --ocr      # OCR fallback for scanned pages
```

OCR additionally needs `tesseract-ocr` (Spanish data) and `poppler`
installed on the system.

## Data sources

- Diario Oficial de la Federación — https://dof.gob.mx/
  (public official gazette; decrees are public acts)
- Presidential stenographic transcripts —
  https://www.gob.mx/presidencia/es/archivo/articulos

Raw documents are not committed to this repo; the pipeline re-downloads
them from the official sources.
