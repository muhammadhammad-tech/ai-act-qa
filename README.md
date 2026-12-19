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
| Keyword (BM25) | 74% (20/27) | 0.54 |
| Embedding (bge-small) | 67% (18/27) | 0.55 |
| **Hybrid (both)** | **74% (20/27)** | **0.65** |

MRR (mean reciprocal rank) rewards putting the right article near the top: 1.0 = always first.

By question type (hits in the top 5):

| Type | Keyword | Embedding | Hybrid |
| --- | --- | --- | --- |
| Numbers (fines, thresholds, deadlines) | 6/6 | 5/6 | 5/6 |
| Lists | 3/3 | 3/3 | 3/3 |
| Facts | 5/6 | 5/6 | 5/6 |
| Yes/no | 5/6 | 3/6 | 5/6 |
| Dates ("when does … apply?") | 1/4 | 2/4 | 2/4 |
| Everyday wording ("can my employer read how employees feel?") | 0/2 | 0/2 | 0/2 |

### Answers

Hybrid retrieval + Gemini (gemini-3.5-flash-lite), graded by Gemini against the reference answers:

| Correct | Partial | Wrong |
| --- | --- | --- |
| **24/30** | 6/30 | **0/30** |

- All 3 unanswerable questions were answered "Not found", so the assistant did not invent rules.
- The 6 partial answers (q03, q13, q19, q21, q22, q23) mostly left out a condition or an exception, the
  part of legal text that matters most in practice.
- To check by hand: q24 ("I use a chatbot at home…") was judged correct although retrieval did not return
  Article 2. Either the answer came from another chunk, or the model used its own knowledge despite the
  instruction to answer only from the excerpts. `results/answers.csv` shows which.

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

- **Embeddings alone were worse than keywords (67% vs 74%)**, mostly on yes/no questions, where exact legal
  terms like "military" or "open-source" matter more than meaning.
- **Hybrid did not find more articles, but it ranked them higher** (MRR 0.54 → 0.65). That matters because
  the language model reads the top chunks first.
- **Everyday wording still failed with every method (0/2).** The answers sit in long articles (Article 2 has
  12 paragraphs, Article 5 lists 8 bans), so the 250-word chunk that holds the answer is dominated by other
  topics. The next fix to test is splitting by paragraph instead of by word count.

- **Zero wrong answers, but 6 incomplete ones.** For legal text, "partly right" is the real risk:
  a missing exception can change the answer.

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
