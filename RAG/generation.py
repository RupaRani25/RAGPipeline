import os
from typing import Any, Dict, List
from RAG.embedding import search_pgvector
from openai import OpenAI


def generate_rag_answer(
    query: str,
    db_dsn: str,
    top_k: int = 5,
    source_type: str | None = None,
    #Prevents the LLM from forcing an answer when none of the retrieved chunks actually relate to the query.
    model: str = "gpt-4o-mini",
    min_similarity: float = 0.35, 
) -> Dict[str, Any]:
    """Retrieve relevant chunks from pgvector and generate a grounded LLM answer."""
    # 1. Retrieve top-k chunks
    retrieved_chunks = search_pgvector(
        query=query,
        db_dsn=db_dsn,
        top_k=top_k,
        source_type=source_type,
    )

    # 2. Filter out low-relevance matches
    relevant_chunks = [
        c for c in retrieved_chunks if c["similarity"] >= min_similarity
    ]

    if not relevant_chunks:
        return {
            "answer": "I could not find relevant information in the indexed documents to answer your question.",
            "sources": [],
        }

    # 3. Format context blocks with numbered source tags
    context_blocks = []
    sources = []
    for idx, chunk in enumerate(relevant_chunks, start=1):
        meta = chunk["metadata"]
        title = meta.get("title", "Untitled")
        source_url = meta.get("source", "Unknown")
        section = " > ".join(
            [meta[h] for h in ("h1", "h2", "h3") if h in meta]
        )

        header = f"[Source {idx}] Title: {title}"
        if section:
            header += f" | Section: {section}"
        header += f" | Link: {source_url}"

        context_blocks.append(f"{header}\n{chunk['content']}")
        sources.append(
            {
                "id": idx,
                "title": title,
                "source": source_url,
                "source_type": meta.get("source_type"),
                "similarity": chunk["similarity"],
            }
        )

    formatted_context = "\n\n---\n\n".join(context_blocks)

    # 4. Call the LLM with strict grounding rules
    system_prompt = (
        "You are an internal technical assistant. Answer the user's question "
        "using ONLY the provided context blocks. "
        "Cite your sources inline using [Source X] notation. "
        "If the context does not contain enough information to answer completely, "
        "explicitly state what is missing without guessing or using outside knowledge."
    )

    user_prompt = f"""Context:
{formatted_context}

Question:
{query}

Answer:"""

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,  # Low temperature reduces hallucination
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": sources,
    }


# ---------------------------------------------------------
# Example Usage
# ---------------------------------------------------------
if __name__ == "__main__":
    DB_DSN = "postgresql://postgres:password@localhost:5432/rag_db"

    result = generate_rag_answer(
        query="How is authentication handled in our architecture?",
        db_dsn=DB_DSN,
        top_k=5,
    )

    print("=== Answer ===")
    print(result["answer"])
    print("\n=== Cited Sources ===")
    for src in result["sources"]:
        print(f"[{src['id']}] {src['title']} ({src['similarity']}) -> {src['source']}")
