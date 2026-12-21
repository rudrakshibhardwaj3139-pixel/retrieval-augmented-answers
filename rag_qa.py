

import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Sample knowledge-base documents
DOCUMENTS = {
    "refund_policy.txt": (
        "Customers can request a full refund within 14 days of purchase if the software "
        "license has not been activated. After 14 days, refunds are not available. "
        "Annual plan renewals can be canceled at least 48 hours before the billing date."
    ),
    "shipping_guide.txt": (
        "Standard domestic shipping takes 3 to 5 business days and is free on orders over $50. "
        "Express shipping takes 1 to 2 business days for a flat fee of $15. "
        "International orders take 7 to 14 business days and may incur customs duties."
    ),
    "support_hours.txt": (
        "Live chat support is available Monday through Friday from 9:00 AM to 6:00 PM IST. "
        "Email support is monitored on weekends for critical outage alerts only."
    ),
}


# 2. Chunk documents into smaller overlapping segments
def chunk_documents(docs: dict[str, str], chunk_size: int = 160, overlap: int = 30) -> list[dict]:
    chunks = []
    for source, text in docs.items():
        start = 0
        chunk_idx = 1
        while start < len(text):
            end = start + chunk_size
            piece = text[start:end].strip()
            if piece:
                chunks.append({
                    "source": source,
                    "chunk_id": f"{source}#chunk{chunk_idx}",
                    "text": piece,
                })
                chunk_idx += 1
            start += chunk_size - overlap
    return chunks


# 3. Embed all chunks using a pretrained sentence embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
chunks = chunk_documents(DOCUMENTS)
chunk_embeddings = model.encode([c["text"] for c in chunks], normalize_embeddings=True)


# 4. Retrieve top chunks + generate grounded answer (or "Not in the documents.")
def answer_question(question: str, top_k: int = 2, min_score: float = 0.35) -> None:
    q_embedding = model.encode([question], normalize_embeddings=True)[0]
    scores = np.dot(chunk_embeddings, q_embedding)
    top_indices = np.argsort(scores)[::-1][:top_k]

    retrieved = [
        (chunks[i], float(scores[i]))
        for i in top_indices
        if float(scores[i]) >= min_score
    ]

    print(f"Question: {question}")
    print("Retrieved Passages:")
    if not retrieved:
        print("  (No passages met the similarity threshold.)")
        print("Answer: Not in the documents.\n" + "-" * 60)
        return

    for chunk, score in retrieved:
        print(f"  - [{chunk['chunk_id']}] (score: {score:.2f}): \"{chunk['text']}\"")

    # Grounded answer built strictly from the top retrieved passage(s)
    best_chunk, _ = retrieved[0]
    print(f"Answer: Based on [{best_chunk['source']}], {best_chunk['text']}")
    print("-" * 60)


if __name__ == "__main__":
    test_questions = [
        "How many days do I have to ask for a refund?",
        "How long does express shipping take and what does it cost?",
        "What is the CEO's phone number?",
    ]
    for q in test_questions:
        answer_question(q)
