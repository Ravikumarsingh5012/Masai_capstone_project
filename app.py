import streamlit as st
import json
import pandas as pd
from guards import guard
from rag import answer_question, chunk_article, chunk_window
from mock_llm import FALLBACK, REFUSAL

st.set_page_config(page_title="Care Desk Console", layout="wide")

# Cache resource to build chunk store once
@st.cache_resource
def load_rag_data():
    # Read rag_choice configuration
    with open("outputs/rag_choice.json", "r", encoding="utf-8") as f:
        choice = json.load(f)

    strategy = choice["strategy"]
    k = choice["k"]
    threshold = choice["threshold"]

    # Load KB articles
    df_kb = pd.read_csv("data/kb_articles.csv")
    chunks_list = []
    for idx, row in df_kb.iterrows():
        art_id = row["article_id"]
        text = row["text"]
        if strategy == "article":
            chunks = chunk_article(text)
        else:
            chunks = chunk_window(text)
        for chunk in chunks:
            chunks_list.append({"article_id": art_id, "chunk_text": chunk})

    return strategy, k, threshold, chunks_list

strategy, k, threshold, chunks_list = load_rag_data()

st.title("Customer Care Desk Console")

# Initialize session state for history tracking
if "history" not in st.session_state:
    st.session_state.history = []

# Streamlit components as specified
question = st.text_input("Ask the care desk", key="question")
ask_btn = st.button("Ask", key="ask")

if ask_btn and question:
    # Run input validation guard
    decision = guard(question)
    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
        st.session_state.history.append({"question": question, "outcome": outcome, "status": "warning"})
    else:
        # Generate answer from cached RAG store
        ans = answer_question(
            question=question,
            strategy=strategy,
            k=k,
            threshold=threshold,
            chunks_list=chunks_list
        )

        if ans in (FALLBACK, REFUSAL):
            st.error(ans)
            st.session_state.history.append({"question": question, "outcome": ans, "status": "error"})
        else:
            st.success(ans)
            st.session_state.history.append({"question": question, "outcome": ans, "status": "success"})

# Sidebar rendering of audit trails
st.sidebar.title("Session History")
for idx, item in enumerate(reversed(st.session_state.history)):
    st.sidebar.markdown(f"**Q:** {item['question']}")
    st.sidebar.markdown(f"**Outcome:** {item['outcome']}")
    st.sidebar.divider()
