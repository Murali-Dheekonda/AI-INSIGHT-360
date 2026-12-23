import glob
import os
import time
from pathlib import Path
import psycopg
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv(override=True)

def load_docs(docs_dir: str = "data/rag_docs") -> list[tuple[str, str]]:
    docs = []
    for path in glob.glob(os.path.join(docs_dir, "**/*.*"), recursive=True):
        if Path(path).suffix.lower() in {".md", ".txt"}:
            with open(path, "r", encoding="utf-8") as f:
                docs.append((path, f.read()))
    return docs

def retrieve_context(question: str, top_k: int = 2) -> list[str]:
    docs = load_docs()
    if not docs:
        return []
    corpus = [text for _, text in docs]
    vec = TfidfVectorizer(stop_words="english")
    matrix = vec.fit_transform(corpus + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    top_idx = scores.argsort()[::-1][:top_k]
    return [corpus[i] for i in top_idx if scores[i] > 0] or [corpus[0]]

def run_rag_agent(question: str, model_id: str = "gpt-4o-mini") -> dict:
    contexts = retrieve_context(question)
    context_block = "\n\n---\n\n".join(contexts)

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer concisely using ONLY the retrieved context below. "
                    "If the context does not contain the answer, say so.\n\n"
                    f"CONTEXT:\n{context_block}"
                ),
            },
            {"role": "user", "content": question},
        ],
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    answer = resp.choices[0].message.content or ""
    usage = resp.usage
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0

    return {
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "model_id": model_id,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }

if __name__ == "__main__":
    result = run_rag_agent("How does AI Insight 360 rank models?")
    print(f"Model: {result['model_id']} | Latency: {result['latency_ms']} ms")
    print(f"Answer: {result['answer']}")
