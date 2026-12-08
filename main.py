"""
PDF-based Retrieval-Augmented Generation (RAG)
- Extracts text from any text-based PDF
- Splits text into overlapping chunks
- Creates embeddings with Sentence Transformers
- Retrieves relevant chunks using cosine similarity
- Builds a grounded prompt
- Optionally generates an answer using an OpenAI-compatible API
"""

import argparse
import os
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def extract_pdf_text(pdf_path: str):
    """Return a list of dictionaries containing page text and page number."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(str(path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": page_number, "text": text.strip()})

    if not pages:
        raise ValueError(
            "No readable text was found. The PDF may be scanned/image-only; "
            "OCR is required for scanned PDFs."
        )
    return pages


def create_chunks(pages, chunk_size=800, chunk_overlap=150):
    """Split each page into character chunks and retain page metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    chunks = []
    step = chunk_size - chunk_overlap

    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({
                    "text": piece,
                    "page": page["page"]
                })
            start += step

    if not chunks:
        raise ValueError("The PDF did not produce any text chunks.")
    return chunks


def build_embeddings(chunks, model):
    """Convert all chunk texts into dense numerical vectors."""
    texts = [chunk["text"] for chunk in chunks]
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=True)


def retrieve_chunks(query, chunks, chunk_embeddings, model, top_k=3):
    """Retrieve top-k chunks ranked by cosine similarity."""
    if not query.strip():
        raise ValueError("Please enter a question.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_embedding = model.encode([query], convert_to_numpy=True)
    scores = cosine_similarity(query_embedding, chunk_embeddings)[0]

    best_indices = np.argsort(scores)[::-1][:min(top_k, len(chunks))]
    results = []

    for index in best_indices:
        results.append({
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "score": float(scores[index])
        })
    return results


def build_prompt(query, retrieved_chunks):
    """Combine retrieved PDF content and the user's question."""
    context_parts = []
    for item in retrieved_chunks:
        context_parts.append(
            f"[PDF page {item['page']} | cosine similarity {item['score']:.4f}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(context_parts)
    return f"""You are an assistant answering questions about an uploaded PDF.
Answer the question using only the context below.
If the context does not contain the answer, say that the PDF does not provide
enough information. Do not invent facts.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""


def generate_answer(prompt):
    """
    Optional generation step.
    Set OPENAI_API_KEY to enable. Without it, the application prints the
    grounded prompt so it can be used with an LLM of your choice.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        return response.choices[0].message.content
    except Exception as exc:
        print(f"\nLLM generation could not be completed: {exc}")
        return None


def run_pipeline(pdf_path, query, top_k=3):
    print("\n[1/4] Extracting PDF text...")
    pages = extract_pdf_text(pdf_path)
    print(f"Extracted text from {len(pages)} page(s).")

    print("\n[2/4] Creating chunks...")
    chunks = create_chunks(pages)
    print(f"Created {len(chunks)} chunk(s).")

    print("\n[3/4] Loading embedding model and creating embeddings...")
    model = SentenceTransformer(MODEL_NAME)
    chunk_embeddings = build_embeddings(chunks, model)
    print(f"Embedding matrix shape: {chunk_embeddings.shape}")

    print("\n[4/4] Searching with cosine similarity...")
    results = retrieve_chunks(query, chunks, chunk_embeddings, model, top_k)

    print("\n========== RETRIEVED CHUNKS ==========")
    for rank, item in enumerate(results, start=1):
        print(f"\nRank {rank} | Page {item['page']} | Score: {item['score']:.4f}")
        print(item["text"])

    prompt = build_prompt(query, results)
    print("\n========== AUGMENTED PROMPT ==========")
    print(prompt)

    answer = generate_answer(prompt)
    if answer:
        print("\n========== GENERATED ANSWER ==========")
        print(answer)
    else:
        print(
            "\nNo LLM API key was detected. Retrieval is complete; the augmented "
            "prompt above is ready to send to an LLM. Set OPENAI_API_KEY to "
            "enable automatic answer generation."
        )


def main():
    parser = argparse.ArgumentParser(description="Ask questions about a PDF using RAG.")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file.")
    parser.add_argument("--question", required=True, help="Question to ask about the PDF.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve.")
    args = parser.parse_args()
    run_pipeline(args.pdf, args.question, args.top_k)


if __name__ == "__main__":
    main()
