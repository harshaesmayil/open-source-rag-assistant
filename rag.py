import fitz
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def load_pdf(path):
    doc = fitz.open(path)
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        pages.append({"page": page_num + 1, "text": text})
    print(f"Loaded {len(pages)} pages")
    return pages

def chunk_text(pages, chunk_size=500, overlap=50):
    chunks = []
    for page in pages:
        text = page["text"].strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append({"text": chunk, "page": page["page"]})
            start = end - overlap
    print(f"Total chunks: {len(chunks)}")
    return chunks

def build_index(chunks):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings_np = np.array(embeddings).astype("float32")
    dimension = embeddings_np.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings_np)
    print(f"Index built with {index.ntotal} vectors")
    return index, embeddings_np

def search(query, index, chunks, k=3):
    query_embedding = model.encode([query])
    query_np = np.array(query_embedding).astype("float32")
    distances, indices = index.search(query_np, k)
    results = []
    for i, idx in enumerate(indices[0]):
        results.append({
            "text": chunks[idx]["text"],
            "page": chunks[idx]["page"],
            "distance": float(distances[0][i])
        })
    return results