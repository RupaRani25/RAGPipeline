import json
import os
from typing import Any, Dict, List

import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector


def embed_texts(
    texts: List[str], model: str = "text-embedding-3-small", batch_size: int = 100
) -> List[List[float]]:
    """Generate embeddings in batches using OpenAI."""
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(input=batch, model=model)
        all_embeddings.extend([item.embedding for item in response.data])

    return all_embeddings


def store_chunks_in_pgvector(
    chunks: List[Dict[str, Any]],
    db_dsn: str,
    embedding_dim: int = 1536,
) -> None:
    """Create schema if needed, embed chunks, and upsert into pgvector."""
    if not chunks:
        return

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)

    with psycopg.connect(db_dsn) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id BIGSERIAL PRIMARY KEY,
                source TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                chunk_index INT NOT NULL,
                content TEXT NOT NULL,
                metadata JSONB NOT NULL,
                embedding VECTOR({embedding_dim})
            )
            """
        )

        # Remove stale chunks for the same document source before inserting updated ones
        sources = list({c["metadata"]["source"] for c in chunks})
        conn.execute("DELETE FROM rag_chunks WHERE source = ANY(%s)", (sources,))

        with conn.cursor() as cur:
            for chunk, vector in zip(chunks, embeddings):
                meta = chunk["metadata"]
                cur.execute(
                    """
                    INSERT INTO rag_chunks (source, content_hash, chunk_index, content, metadata, embedding)
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        meta["source"],
                        meta["content_hash"],
                        meta["chunk_index"],
                        chunk["text"],
                        json.dumps(meta),
                        vector,
                    ),
                )

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS rag_chunks_embedding_idx
            ON rag_chunks USING hnsw (embedding vector_cosine_ops)
            """
        )
        conn.commit()


# ---------------------------------------------------------
# 4. Query Helper (Cosine Similarity Search)
# ---------------------------------------------------------
def search_pgvector(
    query: str, db_dsn: str, top_k: int = 5, source_type: str | None = None
) -> List[Dict[str, Any]]:
    query_vector = embed_texts([query])[0]

    with psycopg.connect(db_dsn) as conn:
        register_vector(conn)
        if source_type:
            rows = conn.execute(
                """
                SELECT content, metadata, 1 - (embedding <=> %s::vector) AS similarity
                FROM rag_chunks
                WHERE metadata->>'source_type' = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query_vector, source_type, query_vector, top_k),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT content, metadata, 1 - (embedding <=> %s::vector) AS similarity
                FROM rag_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query_vector, query_vector, top_k),
            ).fetchall()

    return [
        {"content": r[0], "metadata": r[1], "similarity": round(float(r[2]), 4)}
        for r in rows
    ]


# ---------------------------------------------------------
# Example Integration with Previous Script
# ---------------------------------------------------------
if __name__ == "__main__":
    DB_DSN = "postgresql://postgres:password@localhost:5432/rag_db"

    # Assuming `chunks` comes from `chunk_documents(all_docs)`
    # store_chunks_in_pgvector(chunks, db_dsn=DB_DSN, embedding_dim=1536)

    # Test retrieval
    # results = search_pgvector("How is authentication handled?", db_dsn=DB_DSN, top_k=3)
    # for res in results:
    #     print(res["similarity"], res["metadata"]["title"], res["content"][:150])




# ---------------------------------------------------------
# Run this SQL in your Postgres database (or let the Python script execute it automatically):
# ---------------------------------------------------------
# CREATE EXTENSION IF NOT EXISTS vector;

# CREATE TABLE IF NOT EXISTS rag_chunks (
#     id BIGSERIAL PRIMARY KEY,
#     source TEXT NOT NULL,
#     content_hash TEXT NOT NULL,
#     chunk_index INT NOT NULL,
#     content TEXT NOT NULL,
#     metadata JSONB NOT NULL,
#     embedding VECTOR(1536) -- Match your embedding model's dimension
# );

# -- HNSW index for fast cosine similarity search
# CREATE INDEX IF NOT EXISTS rag_chunks_embedding_idx
# ON rag_chunks USING hnsw (embedding vector_cosine_ops);
