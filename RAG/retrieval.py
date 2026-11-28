import hashlib
import os
import unicodedata
from typing import Any, Dict, List

from atlassian import Confluence
from docling.document_converter import DocumentConverter
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from markdownify import markdownify as md


def clean_text(text: str) -> str:
    """Normalize unicode and strip control characters."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "").replace("\xad", "")
    return text.strip()


def compute_hash(text: str) -> str:
    """Generate a hash to track document changes for incremental updates."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------
# 1. Extract PDF to Markdown
# ---------------------------------------------------------
def extract_pdf(file_path: str) -> Dict[str, Any]:
    converter = DocumentConverter()
    result = converter.convert(file_path)
    markdown_text = clean_text(result.document.export_to_markdown())

    return {
        "content": markdown_text,
        "metadata": {
            "source_type": "pdf",
            "title": os.path.basename(file_path),
            "source": file_path,
            "content_hash": compute_hash(markdown_text),
        },
    }


# ---------------------------------------------------------
# 2. Extract Confluence Pages to Markdown
# ---------------------------------------------------------
def extract_confluence_space(
    url: str, username: str, api_token: str, space_key: str
) -> List[Dict[str, Any]]:
    confluence = Confluence(url=url, username=username, password=api_token, cloud=True)
    pages = confluence.get_all_pages_from_space(
        space=space_key,
        start=0,
        limit=100,
        expand="body.storage,version",
    )

    documents = []
    for page in pages:
        html_body = page.get("body", {}).get("storage", {}).get("value", "")
        # Convert Confluence XHTML storage format to clean Markdown
        markdown_text = clean_text(md(html_body, heading_style="ATX"))

        page_url = f"{url.rstrip('/')}/wiki{page['_links']['webui']}"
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


# ---------------------------------------------------------
# 3. Unified Structure-Aware + Recursive Chunking
# ---------------------------------------------------------
def chunk_documents(
    docs: List[Dict[str, Any]], chunk_size: int = 1000, chunk_overlap: int = 150
) -> List[Dict[str, Any]]:
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    final_chunks = []
    for doc in docs:
        # First pass: split along structural Markdown headers
        header_splits = markdown_splitter.split_text(doc["content"])

        # Second pass: enforce max chunk size while keeping header metadata
        sub_chunks = recursive_splitter.split_documents(header_splits)

        for idx, chunk in enumerate(sub_chunks):
            merged_metadata = {
                **doc["metadata"],
                **chunk.metadata,
                "chunk_index": idx,
            }
            # Prepend document title for better retrieval context
            contextualized_text = f"Document: {doc['metadata']['title']}\n\n{chunk.page_content}"

            final_chunks.append(
                {
                    "text": contextualized_text,
                    "metadata": merged_metadata,
                }
            )

    return final_chunks


# ---------------------------------------------------------
# Example Usage
# ---------------------------------------------------------
if __name__ == "__main__":
    all_docs = []

    # 1. Process local PDF
    if os.path.exists("sample_architecture.pdf"):
        all_docs.append(extract_pdf("sample_architecture.pdf"))

    # 2. Process Confluence Space
    # all_docs.extend(
    #     extract_confluence_space(
    #         url="https://atlassian.net",
    #         username="you@example.com",
    #         api_token="YOUR_ATLASSIAN_API_TOKEN",
    #         space_key="ENG",
    #     )
    # )

    # 3. Create Chunks ready for embedding & vector DB upsert
    chunks = chunk_documents(all_docs, chunk_size=1000, chunk_overlap=150)
    print(f"Generated {len(chunks)} chunks.")
    if chunks:
        print("Sample chunk metadata:", chunks[0]["metadata"])
        print("Sample chunk text:\n", chunks[0]["text"][:300])
