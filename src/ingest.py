"""Step 1: turn the EU AI Act PDF into small, citable chunks.

Usage:
    python src/ingest.py data/ai_act.pdf

Writes data/chunks.jsonl, one chunk per line:
    {"id": "art50-2", "article": "Article 50", "title": "...", "text": "..."}
"""
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

MAX_WORDS = 250  # chunk size; try 150 and 400 later and compare in evaluate.py

ARTICLE_RE = re.compile(r"^Article\s+(\d+[a-z]?)\s*$", re.MULTILINE)
NOISE_RE = re.compile(r"^(OJ L, \d+\.\d+\.\d+( EN)?|EN|ELI: .*|\d+/\d+)\s*$", re.MULTILINE)


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    text = NOISE_RE.sub("", text)          # page headers and footers
    text = re.sub(r"(EN\s+)?OJ L, \d+\.\d+\.\d+(\s+EN)?(\s+\d+/\d+)?", " ", text)  # footers glued to text
    text = re.sub(r"ELI: http://data\.europa\.eu/eli/reg/\s*2024/\s*1689/oj", " ", text)
    text = re.sub(r"-\n(\w)", r"\1", text)  # words split over two lines
    return text


def split_articles(text: str) -> list[dict]:
    """Cut the text at every 'Article N' heading. Recitals before Article 1 are skipped.

    Two traps in the official PDF: the annexes after Article 113 would be glued onto it,
    and a line that only says 'Article 49' also appears inside Annex VIII. So we stop at
    'ANNEX I' and only accept headings in order (1, 2, 3, ...).
    """
    annex = re.search(r"^ANNEX I\s*$", text, re.MULTILINE)
    if annex:
        text = text[:annex.start()]
    matches, expected = [], 1
    for m in ARTICLE_RE.finditer(text):
        if m.group(1) == str(expected):
            matches.append(m)
            expected += 1
    articles = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        lines = body.splitlines()
        title = lines[0].strip().rstrip("`") if lines else ""
        articles.append({
            "number": m.group(1),
            "article": f"Article {m.group(1)}",
            "title": title,
            "body": " ".join(" ".join(lines[1:]).split()),
        })
    return articles


def chunk_article(art: dict, max_words: int = MAX_WORDS) -> list[dict]:
    words = art["body"].split()
    chunks = []
    for n, start in enumerate(range(0, max(len(words), 1), max_words), start=1):
        piece = " ".join(words[start:start + max_words])
        if not piece:
            continue
        chunks.append({
            "id": f"art{art['number']}-{n}",
            "article": art["article"],
            "title": art["title"],
            "text": f"{art['article']} – {art['title']}: {piece}",
        })
    return chunks


def main() -> None:
    pdf = Path(sys.argv[1] if len(sys.argv) > 1 else "data/ai_act.pdf")
    articles = split_articles(read_pdf(pdf))
    chunks = [c for a in articles for c in chunk_article(a)]
    out = Path("data/chunks.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(articles)} articles -> {len(chunks)} chunks -> {out}")
    # Sanity check: the AI Act has 113 articles. Far fewer means the regex missed headings.
    if len(articles) < 100:
        print("WARNING: fewer articles than expected; open the PDF text and check the 'Article N' headings.")


if __name__ == "__main__":
    main()
