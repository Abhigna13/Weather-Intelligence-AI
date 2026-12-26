
from pathlib import Path
import pickle
import os

import faiss
import numpy as np
from groq import Groq


RAG_ROOT = Path(__file__).resolve().parent
VECTOR_STORE_DIR = RAG_ROOT / "vector_store"

INDEX_PATH = VECTOR_STORE_DIR / "weather_faiss.index"
CHUNKS_PATH = VECTOR_STORE_DIR / "weather_chunks.pkl"
VECTORIZER_PATH = VECTOR_STORE_DIR / "tfidf_vectorizer.pkl"


def load_rag_components():
    print("Loading TF-IDF RAG Knowledge Base...")

    index = faiss.read_index(str(INDEX_PATH))

    with open(CHUNKS_PATH, "rb") as file:
        chunks = pickle.load(file)

    with open(VECTORIZER_PATH, "rb") as file:
        vectorizer = pickle.load(file)

    print(f"TF-IDF FAISS loaded: {len(chunks)} chunks")
    return index, chunks, vectorizer


def retrieve_context(query, top_k=3):
    index, chunks, vectorizer = load_rag_components()

    query_vector = vectorizer.transform([query]).toarray()
    query_vector = query_vector.astype(np.float32)

    faiss.normalize_L2(query_vector)

    scores, indices = index.search(query_vector, top_k)

    retrieved_chunks = []

    for score, index_id in zip(scores[0], indices[0]):
        if 0 <= index_id < len(chunks) and score > 0:
            retrieved_chunks.append(chunks[index_id])

    return retrieved_chunks


def generate_llm_answer(query, context):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        print("GROQ_API_KEY is missing.")
        return None

    context_text = "\n\n".join(context)[:10000]

    prompt = f"""
You are Weather Intelligence AI, a weather and climate research assistant.
Answer using the provided context.
Do not invent facts. If information is unavailable, say so.
Keep answers concise and accurate.

CONTEXT:
{context_text}

QUESTION:
{query}
"""

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=256,
            timeout=60
        )

        answer = response.choices[0].message.content
        return answer.strip() if answer else None

    except Exception as error:
        print(f"Groq API Error: {error}")
        return None


def ask_weather_ai(query):
    context = retrieve_context(query)

    if not context:
        return "I couldn't find relevant information in the weather knowledge base."

    answer = generate_llm_answer(query, context)

    if answer:
        return answer

    return "The research assistant could not generate an answer. Please try again."
