import os
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from google import genai
from google.genai import types


@dataclass
class DocumentChunk:
    source: str
    chunk_id: int
    text: str
    embedding: np.ndarray | None = None


def load_and_chunk_documents(docs_dir: str = "docs", chunk_size: int = 350, overlap: int = 50) -> list[DocumentChunk]:
    """Reads all .txt files in docs_dir and splits them into overlapping character chunks."""
    chunks: list[DocumentChunk] = []
    folder = Path(docs_dir)

    if not folder.exists():
        raise FileNotFoundError(f"Directory '{docs_dir}' not found.")

    for filepath in sorted(folder.glob("*.txt")):
        content = filepath.read_text(encoding="utf-8").strip()
        start = 0
        chunk_index = 1

        while start < len(content):
            end = start + chunk_size
            piece = content[start:end].strip()
            if piece:
                chunks.append(
                    DocumentChunk(
                        source=filepath.name,
                        chunk_id=chunk_index,
                        text=piece,
                    )
                )
                chunk_index += 1
            start += chunk_size - overlap

    return chunks


def embed_chunks(client: genai.Client, chunks: list[DocumentChunk]) -> None:
    """Computes and attaches normalized vector embeddings to each chunk."""
    texts = [c.text for c in chunks]
    response = client.models.embed_content(
        model="text-embedding-004",
        contents=texts,
    )
    for chunk, emb_obj in zip(chunks, response.embeddings):
        vec = np.array(emb_obj.values, dtype=np.float32)
        norm = np.linalg.norm(vec)
        chunk.embedding = vec / norm if norm > 0 else vec


def retrieve_top_k(
    client: genai.Client,
    query: str,
    chunks: list[DocumentChunk],
    top_k: int = 2,
    min_score: float = 0.45,
) -> list[tuple[DocumentChunk, float]]:
    """Embeds the query and returns top-k chunks exceeding the cosine similarity threshold."""
    response = client.models.embed_content(
        model="text-embedding-004",
        contents=query,
    )
    q_vec = np.array(response.embeddings[0].values, dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)
    if q_norm > 0:
        q_vec = q_vec / q_norm

    scored: list[tuple[DocumentChunk, float]] = []
    for chunk in chunks:
        if chunk.embedding is not None:
            similarity = float(np.dot(q_vec, chunk.embedding))
            if similarity >= min_score:
                scored.append((chunk, similarity))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def answer_question(client: genai.Client, query: str, chunks: list[DocumentChunk]) -> None:
    """Retrieves supporting passages, prints them, and generates a strictly grounded answer."""
    print("=" * 70)
    print(f"QUESTION: {query}\n")

    matches = retrieve_top_k(client, query, chunks, top_k=2, min_score=0.45)

    if not matches:
        print("RETRIEVED PASSAGES:\n  (No passages met the similarity threshold)\n")
        print("ANSWER:\n  Not in the documents. The provided files do not contain information to answer this question.\n")
        return

    print("RETRIEVED PASSAGES:")
    context_blocks = []
    for chunk, score in matches:
        citation_label = f"[{chunk.source} #chunk-{chunk.chunk_id}]"
        print(f"  - {citation_label} (similarity: {score:.3f}):")
        print(f"    \"{chunk.text}\"\n")
        context_blocks.append(f"{citation_label}\n{chunk.text}")

    joined_context = "\n\n".join(context_blocks)

    prompt = (
        "You are a strict document-grounded assistant.\n"
        "Answer the user's question using ONLY the retrieved passages below.\n"
        "Rules:\n"
        "1. Do NOT use outside knowledge or assumptions.\n"
        "2. Cite the exact source label(s) inline (e.g., [company_handbook.txt #chunk-1]) for every claim.\n"
        "3. If the passages do not contain enough information to answer the question, respond ONLY with:\n"
        "   'Not in the documents.'\n\n"
        f"Retrieved Passages:\n{joined_context}\n\n"
        f"Question: {query}"
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )

    print(f"ANSWER:\n  {response.text.strip()}\n")


if __name__ == "__main__":
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(api_key=api_key)

    print("1. Loading and chunking local documents...")
    doc_chunks = load_and_chunk_documents("docs")
    print(f"   Created {len(doc_chunks)} chunks.\n")

    print("2. Generating vector embeddings...")
    embed_chunks(client, doc_chunks)
    print("   Embeddings ready.\n")

    # Test queries: 2 grounded in docs, 1 completely outside the docs
    test_queries = [
        "How much is the home office stipend and how soon must receipts be submitted?",
        "What is the maximum single document size in PulseDB and how often do backups run?",
        "What is the company policy on bringing pets to the office?",
    ]

    for q in test_queries:
        answer_question(client, q, doc_chunks)
