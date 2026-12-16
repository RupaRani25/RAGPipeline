from typing import Any, Dict, List
from sentence_transformers import CrossEncoder

# Initialize once globally so the model stays cached in memory
reranker_model = CrossEncoder("BAAI/bge-reranker-base", max_length=512)


def rerank_chunks_local(
    query: str,
    chunks: List[Dict[str, Any]],
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """Score (query, chunk_text) pairs with a local CrossEncoder and return top_n."""
    if not chunks:
        return []

    # Create [query, document_text] pairs for cross-attention scoring
    pairs = [[query, chunk["content"]] for chunk in chunks]
    scores = reranker_model.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = round(float(score), 4)

    # Sort descending by cross-encoder relevance score
    reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_n]


