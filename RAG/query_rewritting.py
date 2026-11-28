import json
import os
from typing import Any, Dict, List
from openai import OpenAI
from pydantic import BaseModel


class RewrittenQueries(BaseModel):
    standalone_query: str
    search_queries: List[str]


def rewrite_query(
    user_query: str,
    chat_history: List[Dict[str, str]] | None = None,
    model: str = "gpt-4o-mini",
) -> RewrittenQueries:
    """Resolve chat history references and generate search-friendly query variations."""
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    history_text = ""
    if chat_history:
        # Keep only the last 6 messages (3 turns) to control latency and token cost
        recent = chat_history[-6:]
        history_text = "\n".join(
            [f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent]
        )

    system_prompt = (
        "You are a search query optimizer for a technical documentation RAG system. "
        "Given the conversation history and the latest user message:\n"
        "1. Rewrite the latest message into a self-contained 'standalone_query' by resolving "
        "all pronouns and implicit context from the chat history. Do not answer the question.\n"
        "2. Generate 2 to 3 keyword-rich 'search_queries' (including the standalone query) "
        "using alternative technical phrasing to maximize vector retrieval recall."
    )

    user_prompt = f"""Conversation History:
{history_text or "None"}

Latest User Question:
{user_query}"""

    response = client.beta.chat.completions.parse(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=RewrittenQueries,
    )

    return response.choices.message.parsed


def retrieve_with_rewriting(
    user_query: str,
    db_dsn: str,
    chat_history: List[Dict[str, str]] | None = None,
    top_k_per_query: int = 4,
    final_top_k: int = 5,
) -> Dict[str, Any]:
    """Rewrite the query, search pgvector across variations, and deduplicate chunks."""
    rewritten = rewrite_query(user_query, chat_history)

    seen_chunks = {}
    for q in rewritten.search_queries:
        results = search_pgvector(query=q, db_dsn=db_dsn, top_k=top_k_per_query)
        for item in results:
            # Deduplicate using source + chunk_index
            key = f"{item['metadata']['source']}::{item['metadata']['chunk_index']}"
            if key not in seen_chunks or item["similarity"] > seen_chunks[key]["similarity"]:
                seen_chunks[key] = item

    # Sort all unique chunks by highest similarity score
    ranked_chunks = sorted(
        seen_chunks.values(), key=lambda x: x["similarity"], reverse=True
    )[:final_top_k]

    return {
        "standalone_query": rewritten.standalone_query,
        "search_queries": rewritten.search_queries,
        "chunks": ranked_chunks,
    }


# ---------------------------------------------------------
# Example Multi-Turn Flow
# ---------------------------------------------------------
if __name__ == "__main__":
    DB_DSN = "postgresql://postgres:password@localhost:5432/rag_db"

    history = [
        {"role": "user", "content": "How does our OAuth2 service issue refresh tokens?"},
        {"role": "assistant", "content": "The OAuth2 service issues 30-day refresh tokens stored in Redis..."},
    ]

    # Vague follow-up question
    follow_up = "What happens if Redis goes down during that flow?"

    retrieval = retrieve_with_rewriting(
        user_query=follow_up,
        db_dsn=DB_DSN,
        chat_history=history,
    )

    print("Standalone Query:", retrieval["standalone_query"])
    print("Expanded Queries:", retrieval["search_queries"])
    print(f"Retrieved {len(retrieval['chunks'])} unique chunks.")
    # Pass `retrieval["standalone_query"]` and `retrieval["chunks"]` into your answer generator!
