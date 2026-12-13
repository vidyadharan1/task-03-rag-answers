# Task 03: Retrieval-Augmented Answers (RAG)

**Domain:** Artificial Intelligence & Generative AI  
**Intern ID:** UIN-DEC26-0872  

## Overview
This script implements a lightweight, transparent Retrieval-Augmented Generation (RAG) pipeline in Python using `google-genai` and `numpy`. Instead of relying on model pretraining memory, it answers questions strictly from local text files inside `docs/`, prints the exact retrieved chunks with similarity scores, cites sources inline, and refuses to guess when information is missing.

## How It Works
1. **Chunking (`load_and_chunk_documents`)**: Splits `.txt` files in `docs/` into overlapping 350-character windows (50-character overlap) while preserving the source filename and chunk index.
2. **Embedding (`embed_chunks`)**: Encodes every chunk into a normalized dense vector using `text-embedding-004`.
3. **Retrieval (`retrieve_top_k`)**: Computes cosine similarity between the embedded query and all document chunks, returning the top 2 chunks above a `0.45` similarity threshold.
4. **Grounded Generation (`answer_question`)**: Displays the retrieved passages in the console, instructs `gemini-2.5-flash` (`temperature=0.0`) to cite `[filename #chunk-id]` inline, and enforces a strict `"Not in the documents."` fallback if no relevant passage exists.

## Design Decisions
- **Two-layer defense against hallucination**: First, a cosine similarity threshold (`min_score=0.45`) blocks unrelated queries before calling the LLM; second, the system prompt strictly forbids outside knowledge if a retrieved passage is only tangentially related.
- **Zero heavy vector-DB dependencies**: Using `numpy` dot products over normalized embeddings keeps the script transparent, easy to inspect, and runnable in seconds without external database setup.

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
