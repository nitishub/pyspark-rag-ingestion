from typing import Iterator

import pandas as pd
from fastembed import TextEmbedding
from pyspark.sql import types as T

from src.spark_session import get_spark_session

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def build_output_schema(input_schema: T.StructType) -> T.StructType:
    """Append embedding columns to the Silver chunks schema."""
    return T.StructType(
        list(input_schema.fields)
        + [
            T.StructField("embedding", T.ArrayType(T.FloatType()), nullable=False),
            T.StructField("embedding_model", T.StringType(), nullable=False),
            T.StructField("embedding_dim", T.IntegerType(), nullable=False),
        ]
    )


def run_embedding(
    input_path: str = "data/output/chunks.parquet",
    output_path: str = "data/output/embeddings.parquet",
    model_name: str = DEFAULT_MODEL_NAME,
    num_partitions: int = 2,
) -> None:
    # Pre-warm the local ONNX model cache on the driver once so Spark workers
    # don't race to download the same model files in parallel on the first run.
    print(f"Ensuring embedding model is cached locally: {model_name}")
    TextEmbedding(model_name=model_name)

    spark = get_spark_session("rag-stage2-embed-chunks")

    try:
        # 1. Read Silver chunks
        chunks_df = spark.read.parquet(input_path).repartition(num_partitions)
        output_schema = build_output_schema(chunks_df.schema)

        # 2. Define partition-level batch inference function for mapInPandas
        def embed_partition(batches: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
            # Loaded ONCE per Spark partition (not once per row!)
            model = TextEmbedding(model_name=model_name)

            for pdf in batches:
                if pdf.empty:
                    continue

                texts = pdf["chunk_text"].tolist()
                vectors = [vec.astype("float32").tolist() for vec in model.embed(texts)]

                pdf = pdf.copy()
                pdf["embedding"] = vectors
                pdf["embedding_model"] = model_name
                pdf["embedding_dim"] = len(vectors[0]) if vectors else 0
                yield pdf

        # 3. Apply distributed batch embeddings and write Gold Parquet
        embeddings_df = chunks_df.mapInPandas(embed_partition, schema=output_schema)
        embeddings_df.write.mode("overwrite").parquet(output_path)

        total = spark.read.parquet(output_path).count()
        print(f"Total embedded chunks written: {total} -> {output_path}")

    finally:
        spark.stop()


if __name__ == "__main__":
    run_embedding()