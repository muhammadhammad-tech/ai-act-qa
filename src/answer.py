"""Step 3: answer a question from the retrieved chunks, with article citations.

Usage:
    export GEMINI_API_KEY=...        # free key from https://aistudio.google.com
    python src/answer.py "What practices does the AI Act prohibit?"
"""
import os
import sys

from google import genai

from retrieve import search

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")  # set GEMINI_MODEL to override; check AI Studio for current names

PROMPT = """You answer questions about the EU AI Act (Regulation (EU) 2024/1689).
Use ONLY the excerpts below. After each claim, cite the article in brackets, e.g. [Article 5].
If the excerpts do not contain the answer, reply exactly: "Not found in the retrieved text."
Keep the answer under 120 words.

Excerpts:
{context}

Question: {question}
Answer:"""


def answer(question: str, method: str = "hybrid", k: int = 5) -> dict:
    chunks = search(question, method, k)
    context = "\n\n".join(f"[{c['article']}] {c['text']}" for c in chunks)
    client = genai.Client()  # reads GEMINI_API_KEY
    resp = client.models.generate_content(
        model=MODEL, contents=PROMPT.format(context=context, question=question))
    return {
        "question": question,
        "answer": resp.text.strip(),
        "sources": [c["article"] for c in chunks],
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Which AI practices are prohibited?"
    result = answer(q)
    print(result["answer"])
    print("\nRetrieved:", ", ".join(dict.fromkeys(result["sources"])))
