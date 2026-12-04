import argparse

from src.embed_chunks import DEFAULT_MODEL_NAME, run_embedding
from src.ingest_and_chunk import run_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the PySpark RAG ingestion pipeline (Bronze -> Silver -> Gold)."
    )
    parser.add_argument("--input", default="data/raw/*.txt", help="Input file glob")
    parser.add_argument("--chunks-out", default="data/output/chunks.parquet", help="Silver Parquet path")
    parser.add_argument("--embeddings-out", default="data/output/embeddings.parquet", help="Gold Parquet path")
    parser.add_argument("--chunk-size", type=int, default=180, help="Chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=40, help="Overlap between chunks in characters")
    parser.add_argument("--min-doc-chars", type=int, default=20, help="Minimum document length after cleaning")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="FastEmbed model name")
    args = parser.parse_args()

    print("=== Stage 1: Ingest, Clean, Deduplicate & Chunk (Bronze -> Silver) ===")
    run_ingestion(
        input_path=args.input,
        output_path=args.chunks_out,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        min_doc_chars=args.min_doc_chars,
    )

    print("\n=== Stage 2: Batch Embeddings via mapInPandas (Silver -> Gold) ===")
    run_embedding(
        input_path=args.chunks_out,
        output_path=args.embeddings_out,
        model_name=args.model,
    )

    print("\nPipeline complete!")


if __name__ == "__main__":
    main()