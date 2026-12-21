# Retrieval-Augmented Question Answering (RAG)

A document-based question answering system built for **Task 03: Retrieval-augmented answers**. Instead of relying on a model's pre-trained memory, this script retrieves relevant sections from local documents to generate grounded answers with source citations.

## What Was Built & Design Decisions

* **Document Chunking & Embedding:** Source documents are split into smaller text chunks and converted into vector embeddings so relevant sections can be matched semantically to user queries.
* **Source Citations:** When a question is answered, the script prints the retrieved text passages alongside the final answer so the output can be verified against the source material.
* **Similarity Threshold ("Not in the Documents"):** To prevent hallucinations, the pipeline checks retrieval similarity scores. If no passage meets the relevance threshold, it honestly responds that the answer is not found in the documents.
* **Tech Stack:** Python 3

## Project Structure

```text
retrieval-augmented-answers/
├── rag_qa.py       # Main RAG pipeline script (chunking, embedding, retrieval, and QA)
└── README.md       # Project documentation and setup instructions
