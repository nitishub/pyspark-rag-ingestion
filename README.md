# PySpark RAG Ingestion Pipeline

A scalable, Medallion-architecture (**Bronze → Silver → Gold**) document ingestion pipeline built with **PySpark**, **Apache Arrow**, and **FastEmbed (ONNX)**. It transforms raw text files into cleaned, deduplicated, overlapping chunks and batch-computed vector embeddings stored in **Parquet**, ready for downstream vector databases or RAG agents.

## Architecture

```text
data/raw/*.txt  (Bronze — raw documents)
      │
      ▼  src/ingest_and_chunk.py
         • Clean whitespace (native Spark SQL)
         • Filter short/empty documents
         • Deduplicate by SHA-256 content hash
         • Split into overlapping chunks + repeatable chunk_id
      │
      ▼
data/output/chunks.parquet  (Silver — chunked documents)
      │
      ▼  src/embed_chunks.py
         • Batch ONNX embeddings via mapInPandas + Apache Arrow
         • Loads model once per Spark partition (not once per row)
         • Stores embedding_model & embedding_dim metadata
      │
      ▼
data/output/embeddings.parquet  (Gold — vector-ready table)
```

## Key Design Decisions

- **Native Spark SQL for cleaning & deduplication:** Whitespace normalization, length filtering, and SHA-256 content hashing run directly in Spark's JVM engine rather than slow row-by-row Python UDFs.
- **Content-hash deduplication & repeatable `chunk_id`s:** Documents are deduplicated by `SHA-256(clean_text)` (catching duplicates even across different filenames), and each chunk gets a consistent ID (`<hash_prefix>_<chunk_index>`) so re-runs don't create duplicate records in a vector DB.
- **Partition-level batch inference (`mapInPandas`):** The FastEmbed model (`BAAI/bge-small-en-v1.5`, 384 dims) is loaded **once per Spark partition** and embeds Pandas batches over Apache Arrow.
- **Model metadata in Gold Parquet:** Storing `embedding_model` and `embedding_dim` alongside every vector prevents accidentally mixing embeddings from different models at retrieval time.

## Project Structure

```text
pyspark-rag-ingestion/
├── data/
│   ├── raw/                     # Sample Bronze input documents
│   └── output/                  # Generated Silver & Gold Parquet files (gitignored)
├── src/
│   ├── spark_session.py         # Reusable local SparkSession with Arrow enabled
│   ├── ingest_and_chunk.py      # Stage 1: Bronze -> Silver
│   └── embed_chunks.py          # Stage 2: Silver -> Gold
├── requirements.txt
└── README.md
```

## Quickstart

### Prerequisites
- Python 3.10+
- Java 17 (e.g. `brew install openjdk@17` on macOS with `JAVA_HOME` configured)

### Setup & Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Stage 1: Bronze -> Silver (chunks.parquet)
python -m src.ingest_and_chunk

# Stage 2: Silver -> Gold (embeddings.parquet)
python -m src.embed_chunks
```

## Gold Output Schema (`embeddings.parquet`)

| Column | Type | Description |
|---|---|---|
| `chunk_id` | `string` | Repeatable ID (`<doc_hash[:12]>_<chunk_index>`) |
| `doc_name` | `string` | Source filename |
| `doc_hash` | `string` | SHA-256 hash of cleaned document text |
| `chunk_index` | `int` | 0-based position of chunk within the document |
| `chunk_len` | `int` | Character length of the chunk |
| `chunk_text` | `string` | Cleaned overlapping chunk text |
| `embedding` | `array<float>` | 384-dim embedding vector |
| `embedding_model` | `string` | Model used to generate the embedding |
| `embedding_dim` | `int` | Vector dimensionality (`384`) |
