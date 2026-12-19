"""Optional demo: streamlit run app.py"""
import sys

import streamlit as st

sys.path.insert(0, "src")
from answer import answer  # noqa: E402

st.title("Ask the EU AI Act")
st.caption("Answers come only from the regulation's text, with article citations. Not legal advice.")
method = st.radio("Retriever", ["hybrid", "embedding", "bm25"], horizontal=True)
q = st.text_input("Your question", "Which AI practices are prohibited?")
if st.button("Ask") and q:
    with st.spinner("Searching the regulation..."):
        result = answer(q, method)
    st.write(result["answer"])
    st.caption("Retrieved: " + ", ".join(dict.fromkeys(result["sources"])))
