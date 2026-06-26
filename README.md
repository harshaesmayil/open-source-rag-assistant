# Apple 10-K Financial Assistant

An open-source RAG (Retrieval-Augmented Generation) app that lets you ask questions about Apple's 2024 annual report and get accurate, cited answers powered by Qwen2.5-72B via HuggingFace.

---

## Screenshots

### Main Interface
![Main Interface](screenshots/main.png)

### Answer with Sources and Evaluation Metrics
![Answer with Sources](screenshots/answer.png)

---

## What it does

- Loads Apple's 10-K PDF and chunks it into searchable pieces
- Converts chunks into embeddings using all-MiniLM-L6-v2
- Stores vectors in a FAISS index for fast semantic search
- Retrieves the most relevant chunks for your question
- Sends them to Qwen2.5-72B-Instruct via HuggingFace InferenceClient
- Returns an answer with page citations and evaluation metrics

---

## Features

- Natural language Q&A over a financial PDF
- Source page citations with every answer
- Evaluation metrics: latency, groundedness, relevance, cost estimation
- Hallucination detection at sentence level
- Input validation and refusal guardrails
- Query logging with downloadable JSON log
- Clean Streamlit UI with conversation history

---

## Project Structure

```
open-source-rag-assistant/
│
├── app.py              — Streamlit UI
├── rag.py              — PDF loading, chunking, embeddings, FAISS
├── evaluate.py         — Latency, cost, groundedness, hallucination
├── guardrails.py       — Input validation, context limiting, logging
├── requirements.txt    — Python dependencies
├── README.md           — Project documentation
├── data/               — PDF files
├── screenshots/        — App screenshots
└── logs/               — Query logs
```

---

## Setup

1. Clone the repo
2. Create a virtual environment and activate it
3. Install dependencies
4. Add your HuggingFace token in evaluate.py
5. Put your PDF in the data/ folder
6. Run the app

---

## Commands

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Tech Stack

- Python
- Streamlit
- HuggingFace InferenceClient
- Qwen2.5-72B-Instruct
- sentence-transformers (all-MiniLM-L6-v2)
- FAISS
- PyMuPDF

---

## Model

Open source LLM: Qwen/Qwen2.5-72B-Instruct via HuggingFace Inference API  
Embedding model: sentence-transformers/all-MiniLM-L6-v2

---

## Author

Built as part of an AI/ML learning curriculum covering RAG pipelines, LLM evaluation, and guardrails.