<div align="center">
  <h1>AI PDF Assistant</h1>
  <p><strong>Ask questions and get grounded answers from your own PDF.</strong></p>
  <p>
    <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white">
    <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge">
    <img alt="FAISS" src="https://img.shields.io/badge/FAISS-2563EB?style=for-the-badge">
    <img alt="Groq" src="https://img.shields.io/badge/Groq-F55036?style=for-the-badge">
  </p>
</div>

---

## Overview

Upload a PDF, let the app index its contents, and ask questions in a conversational interface. Retrieval is handled with document embeddings and FAISS; LangGraph connects retrieval to answer generation.

## How it works

```text
PDF upload  ->  Text extraction  ->  Chunking and embeddings  ->  FAISS search  ->  Answer
```

## Run locally

```bash
python -m pip install -r requirements.txt
```

Set your Groq API key, then start the app:

```bash
export GROQ_API_KEY="your-api-key"
streamlit run app.py
```

On Windows PowerShell, use `$env:GROQ_API_KEY="your-api-key"` before running Streamlit. Keep API keys out of source control.
