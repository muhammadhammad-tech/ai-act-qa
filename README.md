# Ask the EU AI Act: a question-answering assistant that measures its own accuracy

Most document chatbots look good in a demo and are never tested. This project answers questions about the
EU AI Act (Regulation (EU) 2024/1689) with article citations, and **measures how often it is right**
on 30 test questions, each checked against the regulation's text.

> Not legal advice. Answers come only from the regulation's text.

## Results

### Retrieval: is the right article in the top 5?

27 answerable questions (the 3 unanswerable ones are scored only in the answer test).

| Retriever | Correct article in top 5 | MRR |
| --- | --- | --- |
| Keyword (BM25) | **74%** (20/27) | 0.54 |
| Embedding (bge-small) | _run on laptop_ | _ |
| Hybrid (both) | _run on laptop_ | _ |

Keyword search by question type:

| Type | Hits |
| --- | --- |
| Numbers (fines, thresholds, deadlines) | 6/6 |
| Lists | 3/3 |
| Facts | 5/6 |
| Yes/no | 5/6 |
| Dates ("when does … apply?") | 1/4 |
| Everyday wording ("can my employer read how employees feel?") | 0/2 |

### Answers

_Fill in after `python src/evaluate.py --answers`:_ _/30 correct, _/30 partial, _/30 wrong.

## What I learned

- **Keyword search is strong on legal facts and weak on how people actually ask.** It found every fine and
  threshold, but none of the questions phrased in everyday language. "Read how employees feel" shares no
  words with the Act's "infer emotions of a natural person in the areas of workplace".
- **"When" questions fail for a structural reason.** All start dates sit in one closing article (Article 113),
  which says "shall apply from" and never repeats the topic of the question, so keyword search cannot connect them.
- **The Act never uses the word "chatbot"**, so "must people be told they are talking to a chatbot?" missed
  Article 50 ("AI systems intended to interact directly with natural persons").
- **Cleaning the PDF mattered more than expected.** Page footers sat in the middle of sentences, the annexes
  were glued onto the last article, and Annex VIII contains a line that looks like an article heading
  ("Article 49"). The PDF also turns the compute threshold 10^25 into "1025", so an answer can be
  confidently wrong even with the right article.

_Add one bullet after the laptop run: did embeddings fix the everyday-wording and date questions, and did hybrid beat both?_

**Next steps with real company data:** test with questions collected from real users, add the annexes as
their own documents, and track the answer score on every change, like a unit test for quality.

## How it works

1. `src/ingest.py` splits the regulation into its 113 articles, removes page footers, then cuts ~250-word chunks that keep their article number.
2. `src/retrieve.py` finds the 5 most relevant chunks with keyword search (BM25), embedding search (bge-small), or both merged by reciprocal rank fusion.
3. `src/answer.py` asks Gemini to answer **only** from those chunks, cite the article for each claim, and say "Not found" otherwise.
4. `src/evaluate.py` scores retrieval (Hit@5, MRR, by question type, with a list of misses) and answers (correct / partial / wrong, judged by Gemini and checked by hand).

## Run it

```bash
pip install -r requirements.txt
# The AI Act PDF (English, OJ L 2024/1689) goes in data/ai_act.pdf. It is in .gitignore.
python src/ingest.py data/ai_act.pdf     # expect: 113 articles -> 240 chunks
python src/evaluate.py                   # retrieval scores for all three retrievers, no API key needed
export GEMINI_API_KEY=...                # free key from aistudio.google.com
python src/answer.py "Which AI practices are prohibited?"
python src/evaluate.py --answers         # full evaluation
streamlit run app.py                     # demo
```

## Test set

`eval/questions.jsonl`: 30 questions, each with the article(s) that answer it and a reference answer
checked against the text. Types: facts, lists, yes/no, numbers, dates, everyday wording, and 3 questions
the Act does not answer (the assistant should say "Not found").
