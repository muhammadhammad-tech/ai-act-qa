"""Step 4: measure how often the assistant is right. This is the part that impresses founders.

Usage:
    python src/evaluate.py                        # retrieval: all retrievers (free, no API calls)
    python src/evaluate.py --retrievers bm25      # only some retrievers
    python src/evaluate.py --answers              # also generate and grade answers (Gemini API)

Reads eval/questions.jsonl. Writes results/retrieval.csv, results/retrieval_by_type.csv,
results/misses.csv and (with --answers) results/answers.csv.
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from retrieve import RETRIEVERS

QUESTIONS = Path("eval/questions.jsonl")
RESULTS = Path("results")
K = 5


def load_questions() -> list[dict]:
    with QUESTIONS.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    RESULTS.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def eval_retrieval(questions: list[dict], methods: list[str]) -> None:
    """Hit@K: was a correct article in the top K chunks? MRR: 1/rank of the first correct one.
    Unanswerable questions have no correct article, so they are left out here."""
    answerable = [q for q in questions if q["gold_articles"]]
    summary, by_type, misses = [], [], []
    for method in methods:
        fn = RETRIEVERS[method]
        per_type = defaultdict(lambda: [0, 0.0, 0])  # hits, reciprocal-rank sum, count
        for q in answerable:
            found = [c["article"] for c in fn(q["question"], K)]
            rank = next((i for i, a in enumerate(found, 1) if a in q["gold_articles"]), None)
            t = per_type[q["type"]]
            t[0] += rank is not None
            t[1] += 1 / rank if rank else 0
            t[2] += 1
            if rank is None:
                misses.append({"retriever": method, "id": q["id"], "question": q["question"],
                               "expected": "; ".join(q["gold_articles"]),
                               "retrieved": "; ".join(dict.fromkeys(found))})
        hits = sum(v[0] for v in per_type.values())
        rr = sum(v[1] for v in per_type.values())
        n = len(answerable)
        summary.append({"retriever": method, f"hit@{K}": round(hits / n, 3), "mrr": round(rr / n, 3), "questions": n})
        print(f"{method:10s} hit@{K}={hits / n:.0%} ({hits}/{n})  MRR={rr / n:.2f}")
        for qtype, (h, r, c) in sorted(per_type.items()):
            by_type.append({"retriever": method, "type": qtype, f"hit@{K}": round(h / c, 3), "questions": c})
            print(f"    {qtype:11s} {h}/{c}")
    write_csv(RESULTS / "retrieval.csv", summary)
    write_csv(RESULTS / "retrieval_by_type.csv", by_type)
    if misses:
        write_csv(RESULTS / "misses.csv", misses)


JUDGE = """Compare the ANSWER with the REFERENCE answer about the EU AI Act.
Reply with one word: CORRECT (same key facts), PARTIAL (some key facts missing or vague) or WRONG.
For an unanswerable question, CORRECT means the answer says it was not found.

QUESTION: {q}
REFERENCE: {ref}
ANSWER: {ans}"""


def eval_answers(questions: list[dict], method: str = "hybrid") -> None:
    from google import genai
    from answer import answer, generate

    client = genai.Client()
    rows, score = [], {"CORRECT": 0, "PARTIAL": 0, "WRONG": 0}
    for q in questions:
        out = answer(q["question"], method, K)
        verdict = generate(client, JUDGE.format(q=q["question"], ref=q["gold_answer"], ans=out["answer"]))
        verdict = (verdict.upper().split() or ["WRONG"])[0].strip(".*")
        verdict = verdict if verdict in score else "WRONG"
        score[verdict] += 1
        rows.append({"id": q["id"], "type": q["type"], "question": q["question"], "verdict": verdict,
                     "answer": out["answer"], "gold": q["gold_answer"]})
        print(f"  {q['id']}: {verdict}")
        time.sleep(9)  # 2 calls per question; the free tier allows 15 calls per minute
    n = len(questions)
    print({k: f"{v}/{n}" for k, v in score.items()})
    write_csv(RESULTS / "answers.csv", rows)
    print("Check results/answers.csv by hand too: the judge model can be wrong.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrievers", default=",".join(RETRIEVERS))
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--answer-retriever", default="hybrid")
    args = ap.parse_args()
    qs = load_questions()
    eval_retrieval(qs, args.retrievers.split(","))
    if args.answers:
        eval_answers(qs, args.answer_retriever)
