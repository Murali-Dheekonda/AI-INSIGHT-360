import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

def evaluate_rag_run(question: str, answer: str, contexts: list[str]) -> dict:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    prompt = (
        "Score the RAG response from 0.0 to 1.0 as JSON with keys "
        "'groundedness_score' (supported by context) and 'relevance_score' (answers question).\n\n"
        f"Question: {question}\n"
        f"Contexts: {chr(10).join(contexts)}\n"
        f"Answer: {answer}"
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    data = json.loads(resp.choices[0].message.content or "{}")
    return {
        "groundedness_score": float(data.get("groundedness_score", 0.0)),
        "relevance_score": float(data.get("relevance_score", 0.0)),
    }

if __name__ == "__main__":
    from src.agents.rag_agent import run_rag_agent
    run = run_rag_agent("How does AI Insight 360 rank models?")
    scores = evaluate_rag_run(run["question"], run["answer"], run["contexts"])
    print(scores)
