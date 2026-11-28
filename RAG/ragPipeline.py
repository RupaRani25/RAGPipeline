import hashlib
import json
import os
import unicodedata
from typing import Any, Dict, List

import psycopg
from atlassian import Confluence
from docling.document_converter import DocumentConverter
from dotenv import load_dotenv
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from markdownify import markdownify as md
from openai import OpenAI
from pgvector.psycopg import register_vector
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

load_dotenv()


# =========================================================
# 1. Data Models & Utilities
# =========================================================
class RewrittenQueries(BaseModel):
    standalone_query: str
    search_queries: List[str]


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return text.replace("\x00", "").replace("\xad", "").strip()


def compute_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# =========================================================
# 2. Extractors (PDF & Confluence)
# =========================================================
class DocumentExtractor:
    def __init__(self):
        self._pdf_converter = None

    @property
    def pdf_converter(self) -> DocumentConverter:
        if self._pdf_converter is None:
            self._pdf_converter = DocumentConverter()
        return self._pdf_converter

    def extract_pdf(self, file_path: str) -> Dict[str, Any]:
        result = self.pdf_converter.convert(file_path)
        markdown_text = clean_text(result.document.export_to_markdown())
        return {
            "content": markdown_text,
            "metadata": {
                "source_type": "pdf",
                "title": os.path.basename(file_path),
                "source": os.path.abspath(file_path),
                "content_hash": compute_hash(markdown_text),
            },
        }

    def extract_confluence_space(
        self,
        url: str,
        username: str,
        api_token: str,
        space_key: str,
        cloud: bool = True,
    ) -> List[Dict[str, Any]]:
        confluence = Confluence(
            url=url, username=username, password=api_token, cloud=cloud
        )
        pages = confluence.get_all_pages_from_space(
            space=space_key, start=0, limit=100, expand="body.storage,version"
        )

        documents = []
        for page in pages:
            html_body = page.get("body", {}).get("storage", {}).get("value", "")
            markdown_text = clean_text(md(html_body, heading_style="ATX"))
            prefix = "/wiki" if cloud else ""
            page_url = f"{url.rstrip('/')}{prefix}{page['_links']['webui']}"

            documents.append(
                {
                    "content": markdown_text,
                    "metadata": {
                        "source_type": "confluence",
                        "page_id": page["id"],
                        "title": page["title"],
                        "space_key": space_key,
                        "source": page_url,
                        "version": page.get("version", {}).get("number"),
                        "last_modified": page.get("version", {}).get("when"),
                        "content_hash": compute_hash(markdown_text),
                    },
                }
            )
        return documents


# =========================================================
# 3. Structure-Aware + Recursive Chunker
# =========================================================
class DocumentChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
            strip_headers=False,
        )
        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_documents(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        final_chunks = []
        for doc in docs:
            header_splits = self.markdown_splitter.split_text(doc["content"])
            sub_chunks = self.recursive_splitter.split_documents(header_splits)

            for idx, chunk in enumerate(sub_chunks):
                merged_metadata = {
                    **doc["metadata"],
                    **chunk.metadata,
                    "chunk_index": idx,
                }
                contextualized_text = (
                    f"Document: {doc['metadata']['title']}\n\n{chunk.page_content}"
                )
                final_chunks.append(
                    {
                        "text": contextualized_text,
                        "metadata": merged_metadata,
                    }
                )
        return final_chunks


# =========================================================
# 4. Complete RAG Pipeline (pgvector + Hybrid + Rerank + LLM)
# =========================================================
class RAGPipeline:
    def __init__(
        self,
        db_dsn: str,
        embedding_model: str = "text-embedding-3-small",
        embedding_dim: int = 1536,
        llm_model: str = "gpt-4o-mini",
        reranker_model_name: str = "BAAI/bge-reranker-base",
    ):
        self.db_dsn = db_dsn
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.llm_model = llm_model
        self.openai = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.reranker = CrossEncoder(reranker_model_name, max_length=512)
        self._init_db()

    def _init_db(self) -> None:
        """Create pgvector extension, table with generated tsvector, and HNSW/GIN indexes."""
        with psycopg.connect(self.db_dsn) as conn:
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
                    embedding VECTOR({self.embedding_dim}),
                    fts TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS rag_chunks_embedding_idx
                ON rag_chunks USING hnsw (embedding vector_cosine_ops)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS rag_chunks_fts_idx
                ON rag_chunks USING GIN (fts)
                """
            )
            conn.commit()

    def embed_texts(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.openai.embeddings.create(input=batch, model=self.embedding_model)
            all_embeddings.extend([item.embedding for item in resp.data])
        return all_embeddings

    def ingest_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """Skip unchanged sources via content_hash; re-embed and upsert changed ones."""
        if not chunks:
            return 0

        # Group chunks by source
        chunks_by_source: Dict[str, List[Dict[str, Any]]] = {}
        for chunk in chunks:
            src = chunk["metadata"]["source"]
            chunks_by_source.setdefault(src, []).append(chunk)

        chunks_to_insert = []
        sources_to_replace = []

        with psycopg.connect(self.db_dsn) as conn:
            for src, src_chunks in chunks_by_source.items():
                new_hash = src_chunks[0]["metadata"]["content_hash"]
                row = conn.execute(
                    "SELECT content_hash FROM rag_chunks WHERE source = %s LIMIT 1",
                    (src,),
                ).fetchone()

                if row and row[0] == new_hash:
                    print(f"[Skip] Unchanged: {src}")
                    continue

                sources_to_replace.append(src)
                chunks_to_insert.extend(src_chunks)

        if not chunks_to_insert:
            return 0

        embeddings = self.embed_texts([c["text"] for c in chunks_to_insert])

        with psycopg.connect(self.db_dsn) as conn:
            register_vector(conn)
            conn.execute(
                "DELETE FROM rag_chunks WHERE source = ANY(%s)", (sources_to_replace,)
            )
            with conn.cursor() as cur:
                for chunk, vector in zip(chunks_to_insert, embeddings):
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
            conn.commit()

        print(f"[Ingested] {len(chunks_to_insert)} chunks across {len(sources_to_replace)} sources.")
        return len(chunks_to_insert)

    def rewrite_query(
        self, user_query: str, chat_history: List[Dict[str, str]] | None = None
    ) -> RewrittenQueries:
