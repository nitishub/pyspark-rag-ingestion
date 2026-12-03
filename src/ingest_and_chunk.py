from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType

from src.spark_session import get_spark_session


def chunk_text(text: str, chunk_size: int = 180, chunk_overlap: int = 40) -> list[str]:
    """Split text into overlapping character chunks."""
    if not text:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    step = chunk_size - chunk_overlap

    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
        start += step

    return chunks


def run_ingestion(
    input_path: str = "data/raw/*.txt",
    output_path: str = "data/output/chunks.parquet",
    chunk_size: int = 180,
    chunk_overlap: int = 40,
    min_doc_chars: int = 20,
) -> None:
    spark = get_spark_session("rag-stage1-ingest-and-chunk") # Spark session is an interface to the Spark runtime

    try:
        # 1. Read raw documents (Bronze) — wholetext=True keeps 1 file = 1 row
        raw_df = (
            spark.read.text(input_path, wholetext=True)
            .withColumn("source_path", F.input_file_name())
            .withColumn("doc_name", F.element_at(F.split(F.col("source_path"), "/"), -1))
            .withColumnRenamed("value", "raw_text")
        )
        raw_count = raw_df.count()

        # Debug: show raw DataFrame content
        # raw_df.show(truncate=False)

        # 2. Clean text using built-in Spark functions (runs in JVM — fast!)
        # Collapse runs of spaces/tabs/newlines into a single space, then trim edges
        cleaned_df = (
            raw_df
            .withColumn("clean_text", F.trim(F.regexp_replace(F.col("raw_text"), r"\s+", " ")))
            .filter(F.length(F.col("clean_text")) >= min_doc_chars)
        )
        valid_count = cleaned_df.count()

        # 3. Deduplicate by content hash (SHA-256)
        # Hashing clean_text catches duplicates even if filenames differ
        deduped_df = (
            cleaned_df
            .withColumn("doc_hash", F.sha2(F.col("clean_text"), 256))
            .dropDuplicates(["doc_hash"])
        )
        deduped_count = deduped_df.count()

        # 4. Split each document into overlapping chunks, then explode into 1 row per chunk
        chunk_udf = F.udf(
            lambda t: chunk_text(t, chunk_size=chunk_size, chunk_overlap=chunk_overlap),
            ArrayType(StringType()),
        )

        chunks_df = (
            deduped_df
            .withColumn("chunks", chunk_udf(F.col("clean_text")))
            .select(
                "doc_name",
                "source_path",
                "doc_hash",
                F.posexplode("chunks").alias("chunk_index", "chunk_text"),
            )
            .withColumn(
                "chunk_id",
                F.concat_ws("_", F.substring(F.col("doc_hash"), 1, 12), F.col("chunk_index")),
            )
            .withColumn("chunk_len", F.length(F.col("chunk_text")))
            .select("chunk_id", "doc_name", "doc_hash", "chunk_index", "chunk_len", "chunk_text")
        )

        # 5. Write Silver layer to Parquet
        chunks_df.write.mode("overwrite").parquet(output_path)

        chunk_count = chunks_df.count()
        print(f"Raw files read:       {raw_count}")
        print(f"After min-len filter: {valid_count}")
        print(f"After deduplication:  {deduped_count}")
        print(f"Total chunks written: {chunk_count} -> {output_path}")

    finally:
        spark.stop()


if __name__ == "__main__":
    run_ingestion()