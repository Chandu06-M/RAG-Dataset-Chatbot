import os
import streamlit as st
from dotenv import load_dotenv
from rag_pipeline import DatasetRAG, REFUSAL

load_dotenv()

st.set_page_config(page_title="College FAQ RAG Chatbot", page_icon="🎓", layout="wide")
st.title("🎓 College FAQ — RAG Chatbot")
st.caption("Ask questions about the sample college FAQ dataset. Answers are grounded in retrieved dataset records.")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Number of retrieved records (top-k)", 1, 5, 3)
    show_sources = st.checkbox("Show retrieved source records", value=True)
    st.markdown("---")
    st.write("**Grounding rule**")
    st.caption("The chatbot should answer only from the supplied CSV. Unsupported questions receive a fixed refusal.")

@st.cache_resource(show_spinner="Loading embedding model and building FAISS index...")
def load_rag():
    return DatasetRAG(
        csv_path="data/college_faq.csv",
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.30")),
    )

try:
    rag = load_rag()
except Exception as exc:
    st.error(f"Could not initialize the chatbot: {exc}")
    st.info("Check that dependencies are installed, the CSV exists, and GROQ_API_KEY is configured in your .env file.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources") and show_sources:
            with st.expander("Retrieved dataset sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"**Record {source['id']} — {source['category']}**  \n"
                        f"Question: {source['question']}  \n"
                        f"Similarity: `{source['score']:.3f}`"
                    )
                    st.caption(source["answer"])

question = st.chat_input("Ask something about admissions, exams, library, placements...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset and preparing an answer..."):
            try:
                result = rag.answer(question, top_k=top_k)
                st.markdown(result["answer"])
                if show_sources and result["sources"]:
                    with st.expander("Retrieved dataset sources", expanded=False):
                        for source in result["sources"]:
                            st.markdown(
                                f"**Record {source['id']} — {source['category']}**  \n"
                                f"Question: {source['question']}  \n"
                                f"Similarity: `{source['score']:.3f}`"
                            )
                            st.caption(source["answer"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as exc:
                error_message = f"An error occurred while generating the answer: {exc}"
                st.error(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message})

if st.session_state.messages:
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

with st.expander("About this project"):
    st.write(
        "This application cleans a CSV dataset, converts each FAQ record into searchable text, "
        "creates Sentence Transformer embeddings, stores them in a FAISS similarity index, "
        "retrieves the top-k records, and sends only those records plus the question to Groq."
    )
