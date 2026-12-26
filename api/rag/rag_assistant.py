from pathlib import Path
import pickle
import requests

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# PATHS
# ============================================================

RAG_ROOT = Path(__file__).resolve().parent

VECTOR_STORE_DIR = RAG_ROOT / "vector_store"

# New semantic vector store
SEMANTIC_INDEX_PATH = VECTOR_STORE_DIR / "semantic_faiss.index"
SEMANTIC_CHUNKS_PATH = VECTOR_STORE_DIR / "semantic_chunks.pkl"
EMBEDDING_MODEL_PATH = VECTOR_STORE_DIR / "embedding_model.txt"

# Existing TF-IDF vector store
TFIDF_INDEX_PATH = VECTOR_STORE_DIR / "weather_faiss.index"
TFIDF_CHUNKS_PATH = VECTOR_STORE_DIR / "weather_chunks.pkl"
TFIDF_VECTORIZER_PATH = VECTOR_STORE_DIR / "tfidf_vectorizer.pkl"


# ============================================================
# SEMANTIC EMBEDDING MODEL
# ============================================================

MODEL_NAME = "all-MiniLM-L6-v2"


def load_semantic_model():

    print("Loading semantic embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print(
        f"? Embedding model loaded: {MODEL_NAME}"
    )

    return model


# ============================================================
# LOAD SEMANTIC RAG COMPONENTS
# ============================================================

def load_rag_components():

    print("Loading Semantic RAG Knowledge Base...")

    if not SEMANTIC_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Semantic FAISS index not found:\n"
            f"{SEMANTIC_INDEX_PATH}"
        )

    if not SEMANTIC_CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Semantic chunks file not found:\n"
            f"{SEMANTIC_CHUNKS_PATH}"
        )

    # Load semantic FAISS index
    index = faiss.read_index(
        str(SEMANTIC_INDEX_PATH)
    )

    # Load knowledge chunks
    with open(
        SEMANTIC_CHUNKS_PATH,
        "rb"
    ) as file:

        chunks = pickle.load(file)

    # Load embedding model
    model = load_semantic_model()

    print("? Semantic FAISS vector store loaded")
    print(
        f"? Knowledge chunks: {len(chunks)}"
    )
    print(
        f"? Embedding dimension: {index.d}"
    )

    return index, chunks, model


# ============================================================
# SEMANTIC RETRIEVAL
# ============================================================

def retrieve_context(query, top_k=3):

    index, chunks, model = (
        load_rag_components()
    )

    # Convert user query into semantic embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = (
        query_embedding
        .astype(np.float32)
    )

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(
        query_embedding
    )

    # Search semantic FAISS index
    scores, indices = index.search(
        query_embedding,
        top_k
    )

    retrieved_chunks = []

    print("\nSEMANTIC RAG RETRIEVAL")

    for rank, (score, index_id) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if index_id < 0 or index_id >= len(chunks):
            continue

        chunk = chunks[index_id]

        print(
            f"Result {rank} | "
            f"Semantic Similarity Score: "
            f"{score:.4f}"
        )

        retrieved_chunks.append(chunk)

    return retrieved_chunks


# ============================================================
# GENERATE ANSWER USING GROQ
# ============================================================

def generate_llm_answer(query, context):

    import os
    from groq import Groq

    context_text = "\n\n".join(context)[:10000]

    prompt = f"""
You are Weather Intelligence AI, a weather and climate research assistant.

Answer using the provided context.

IMPORTANT:
- Use previous agent interactions when asked about earlier discussions.
- Do not invent facts.
- If information is unavailable in context, clearly say so.
- Keep answers concise and accurate.

PROVIDED CONTEXT:
{context_text}

USER QUESTION:
{query}

ANSWER:
"""

    try:
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            print("GROQ_API_KEY is missing.")
            return None

        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=256,
            timeout=60
        )

        answer = response.choices[0].message.content

        if not answer:
            print("Groq returned an empty response.")
            return None

        return answer.strip()

    except Exception as error:
        print(f"Groq API Error: {error}")
        return None


# ============================================================
# MAIN RAG + LLM ASSISTANT
# ============================================================

def ask_weather_ai(query):

    print(
        "\n" + "=" * 60
    )

    print(
        "WEATHER INTELLIGENCE AI"
    )

    print(
        "=" * 60
    )

    print(
        f"\nUser Question: {query}"
    )

    # Retrieve relevant knowledge
    context = retrieve_context(
        query,
        top_k=3
    )

    if not context:

        print(
            "\nNo relevant knowledge found."
        )

        return (
            "I could not find relevant information "
            "in the Weather Knowledge Base."
        )

    # Generate answer using Llama
    print(
        "\nGenerating answer using "
        "Llama 3.2 3B..."
    )

    answer = generate_llm_answer(
        query,
        context
    )

    if answer is None:

        return (
            "Unable to generate an answer "
            "using the cloud LLM."
        )

    print(
        "\nRAG + LLM ANSWER"
    )

    print(
        "-" * 60
    )

    print(answer)

    print(
        "-" * 60
    )

    return answer


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    question = input(
        "\nAsk Weather Intelligence AI: "
    ).strip()

    if question:

        ask_weather_ai(
            question
        )

    else:

        print(
            "Please enter a question."
        )
