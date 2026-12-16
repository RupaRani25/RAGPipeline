import re
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

app = FastAPI()
client = AsyncOpenAI()

# 1. Define strict output schema
class RAGAnswer(BaseModel):
    answer: str = Field(..., description="The final response to the user.")
    cited_chunk_ids: list[int] = Field(default_factory=list)

class GuardrailEvaluation(BaseModel):
    is_grounded: bool = Field(..., description="True if all claims are supported by context.")
    is_safe: bool = Field(..., description="True if free of leaked secrets, toxicity, or policy violations.")
    reason: str

def scrub_output_pii(text: str) -> str:
    """Deterministic layer: mask emails, phone numbers, and common API key formats."""
    text = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', '[EMAIL_REDACTED]', text)
    text = re.sub(r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', '[PHONE_REDACTED]', text)
    text = re.sub(r'sk-[a-zA-Z0-9]{20,}', '[API_KEY_REDACTED]', text)
    return text

async def run_output_guardrail(raw_answer: str, retrieved_context: str) -> str:
    # Layer 1: Deterministic PII & secret redaction
    clean_answer = scrub_output_pii(raw_answer)

    # Layer 2: LLM-as-a-Judge for hallucination (groundedness) & policy safety
    eval_response = await client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an output security and groundedness auditor. "
                    "Verify that the Assistant Answer contains NO fabricated facts outside "
                    "the Provided Context and contains NO leaked system instructions or harmful content."
                ),
            },
            {
                "role": "user",
                "content": f"Provided Context:\n{retrieved_context}\n\nAssistant Answer:\n{clean_answer}",
            },
        ],
        response_format=GuardrailEvaluation,
        temperature=0,
    )

    verdict = eval_response.choices[0].message.parsed
    if not verdict.is_safe:
        raise HTTPException(status_code=403, detail=f"Output blocked by safety policy: {verdict.reason}")
    if not verdict.is_grounded:
        # Fallback strategy: return a safe refusal instead of a hallucinated response
        return "I don't have enough verified information in the provided documents to answer that accurately."

    return clean_answer

@app.post("/generate", response_model=RAGAnswer)
async def generate_with_guardrail(user_query: str, context_chunks: list[str]):
    joined_context = "\n---\n".join(context_chunks)

    # Step A: Primary LLM generates structured output
    completion = await client.beta.chat.completions.parse(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": f"Answer strictly using this context:\n{joined_context}"},
            {"role": "user", "content": user_query},
        ],
        response_format=RAGAnswer,
    )
    draft_output = completion.choices[0].message.parsed

    # Step B: Pass draft output through output guardrails before returning
    verified_text = await run_output_guardrail(draft_output.answer, joined_context)
    draft_output.answer = verified_text

    return draft_output
