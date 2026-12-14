import streamlit as st
import os
from typing import TypedDict

from langgraph.graph import StateGraph
from langchain_groq import ChatGroq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")  
st.set_page_config(page_title="📄 AI PDF Assistant", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ink: #e8eefc;
        --muted: #9eacc7;
        --surface: #111a2d;
        --line: rgba(167, 187, 225, .15);
        --accent: #73e0c1;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(39, 93, 120, .25), transparent 38%),
            #0a1020;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1120px;
        padding: 3rem 2rem 5rem;
    }
    .hero {
        padding: 2rem 0 2.25rem;
        border-bottom: 1px solid var(--line);
        margin-bottom: 2rem;
    }
    .eyebrow {
        color: var(--accent);
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .hero h1 {
        color: var(--ink);
        font-size: clamp(2.4rem, 6vw, 4.2rem);
        letter-spacing: -.055em;
        line-height: 1.05;
        margin: .8rem 0;
    }
    .hero p, .helper { color: var(--muted); }
    [data-testid="stFileUploader"] section {
        background: var(--surface);
        border: 1px dashed rgba(115, 224, 193, .45);
        border-radius: 18px;
        padding: 1.2rem;
    }
    [data-testid="stTextInput"] input {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        color: var(--ink);
        min-height: 3rem;
    }
    [data-testid="stButton"] button {
        background: var(--accent);
        border: 0;
        border-radius: 999px;
        color: #08251f;
        font-weight: 700;
        min-height: 2.8rem;
        padding: 0 1.5rem;
    }
    [data-testid="stChatMessage"] {
        background: rgba(17, 26, 45, .8);
        border: 1px solid var(--line);
        border-radius: 16px;
    }
    </style>
    <div class="hero">
        <div class="eyebrow">Your documents, understood</div>
        <h1>Ask your PDF<br>anything.</h1>
        <p>Drop in a document and get clear answers grounded in its contents.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

class GraphState(TypedDict):
    question: str
    context: str
    answer: str
    chat_history: list

if uploaded_file is not None and "graph" not in st.session_state:

    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    loader = PyPDFLoader("temp.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings()
    vectorstore = FAISS.from_documents(split_docs, embeddings)
    retriever = vectorstore.as_retriever()

    llm = ChatGroq(model="llama-3.1-8b-instant")

    def retrieve_node(state):
        docs = vectorstore.similarity_search(state["question"])
        context = " ".join([doc.page_content for doc in docs])
        return {"context": context}

    def generate_node(state):
        prompt = f"""
Context:
{state['context']}

Question:
{state['question']}
"""
        response = llm.invoke(prompt)
        new_history = state["chat_history"] + [
            f"User: {state['question']}",
            f"AI: {response.content}"
        ]
        return {
            "answer": response.content,
            "chat_history": new_history
        }

    builder = StateGraph(GraphState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.set_entry_point("retrieve")
    builder.add_edge("retrieve", "generate")
    builder.set_finish_point("generate")

    st.session_state.graph = builder.compile()
    st.session_state.chat_history = []

st.markdown('<p class="helper">Start by adding a PDF, then ask a question about it.</p>', unsafe_allow_html=True)
question = st.text_input("Your question", placeholder="What are the key takeaways?")

if uploaded_file is None:
    st.warning("Please upload a PDF first 📄")

if uploaded_file is not None and "graph" in st.session_state and st.button("Ask") and question:
    try:
        result = st.session_state.graph.invoke({
            "question": question,
            "chat_history": st.session_state.chat_history
        })
        st.session_state.chat_history = result["chat_history"]

        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.write(result["answer"])

    except Exception as e:
        st.error(f"Error: {e}")

if uploaded_file is not None and "graph" not in st.session_state:
    st.info("Upload PDF to initialize AI")
