from pathlib import Path
from dotenv import load_dotenv

import pickle
import faiss

from sentence_transformers import SentenceTransformer
import os
from groq import Groq

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

VECTOR_STORE_DIR = BASE_DIR / "api" / "rag" / "vector_store"

FAISS_INDEX_PATH = VECTOR_STORE_DIR / "semantic_faiss.index"
CHUNKS_PATH = VECTOR_STORE_DIR / "semantic_chunks.pkl"
METADATA_PATH = VECTOR_STORE_DIR / "semantic_metadata.pkl"
EMBEDDING_MODEL_PATH = VECTOR_STORE_DIR / "embedding_model.txt"


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "openai/gpt-oss-120b"

TOP_K = 3


# ============================================================
# LOAD SEMANTIC RAG COMPONENTS
# ============================================================
def load_rag_components():
    print("Loading LangChain RAG components...")

    print("Loading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("Loading semantic FAISS vector store...")
    index = faiss.read_index(str(FAISS_INDEX_PATH))

    print("Loading knowledge chunks...")
    with open(CHUNKS_PATH, "rb") as file:
        chunks = pickle.load(file)

    with open(METADATA_PATH, "rb") as file:
        metadata = pickle.load(file)

    print("Loading Groq LLM...")
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing.")

    llm = Groq(api_key=api_key)

    print("âœ“ Embedding model:", EMBEDDING_MODEL_NAME)
    print("âœ“ Semantic FAISS vector store loaded")
    print("âœ“ Knowledge chunks:", len(chunks))
    print("âœ“ Embedding dimension:", index.d)
    print("âœ“ Groq LLM:", LLM_MODEL_NAME)

    return embedding_model, index, chunks, metadata, llm

# ============================================================
# SEMANTIC RETRIEVAL
# ============================================================

def retrieve_context(
    question,
    embedding_model,
    index,
    chunks,
    top_k=TOP_K
):
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    retrieved_chunks = []

    print("\nLANGCHAIN SEMANTIC RETRIEVAL")
    print("-" * 60)

    for rank, (score, index_id) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):
        if index_id < 0:
            continue

        chunk = chunks[index_id]

        print(
            f"Result {rank} | "
            f"Semantic Similarity Score: {score:.4f}"
        )

        retrieved_chunks.append(chunk)

    return retrieved_chunks


# ============================================================
# LANGCHAIN RAG PROMPT
# ============================================================

def build_prompt(question, retrieved_chunks):

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
You are Weather Intelligence AI, a research assistant.

PROJECT KNOWLEDGE:
{context}

USER QUESTION:
{question}

STRICT INSTRUCTIONS:
- Answer the exact question asked.
- Preserve the facts and technical meaning of project knowledge.
- Do not change numerical values or model names.
- Do not invent project capabilities or implementation details.
- Do not claim satellite metrics are deployed ML features unless
  explicitly confirmed by project knowledge.
- Distinguish general scientific concepts from implemented features.
- Do not add unsupported examples or probabilities.
- If information is missing, say it is unavailable in project knowledge.
- Use clear headings and properly formatted Markdown.
- Do not use Markdown tables in the answer.
- Present scientific knowledge in approximately four concise paragraphs.
- Use at most three short headings and avoid long lists.
- Mention the 13 model inputs briefly when relevant without repeating their full descriptions.
- Do not omit relevant information.

ANSWER:
"""

    return prompt


# LANGCHAIN LLM GENERATION
# ============================================================

def generate_answer(
    question,
    retrieved_chunks,
    llm
):
    prompt = build_prompt(
        question,
        retrieved_chunks
    )

    print("\nGenerating answer using Groq...")

    response = llm.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_tokens=3000,
        timeout=60
    )

    answer = response.choices[0].message.content

    if answer:
        answer = answer.replace("âs", "'s")
        answer = answer.replace("â The", " — The")
        answer = answer.replace("â ", " — ")
        answer = answer.replace("â", "-")

    if not answer:
        raise RuntimeError("Groq returned an empty response.")

    return answer.strip()


# ============================================================
# COMPLETE LANGCHAIN RAG PIPELINE
# ============================================================


def ask_weather_ai(question):

    embedding_model, index, chunks, metadata, llm = load_rag_components()

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    scores, indices = index.search(query_embedding, TOP_K)

    retrieved_chunks = []
    source_evidence = []

    for rank, (score, index_id) in enumerate(
        zip(scores[0], indices[0]), start=1
    ):
        if index_id < 0:
            continue

        chunk = chunks[index_id]
        retrieved_chunks.append(chunk)

        source = metadata[index_id].get('source', 'Unknown source')
        section = metadata[index_id].get('section', 'Unknown section')
        source_evidence.append(
            f"\n[Retrieved Knowledge {rank} | Source: {source} | "
            f"Section: {section} | Similarity: {score:.4f}]\n{chunk}"
        )

    if not retrieved_chunks:
        return "No relevant scientific knowledge found in the project knowledge base."

    answer = generate_answer(question, retrieved_chunks, llm)

    return (
        answer
        + "\n\n--- RETRIEVED PROJECT KNOWLEDGE ---\n"
        + "\n".join(source_evidence)
    )


def ask_weather_ai_with_sources(question):
    """
    Structured RAG response for the Weather Research Assistant.
    Keeps the legacy ask_weather_ai() function unchanged.
    """

    embedding_model, index, chunks, metadata, llm = load_rag_components()

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    scores, indices = index.search(query_embedding, TOP_K)

    retrieved_chunks = []
    sources = []

    for score, index_id in zip(scores[0], indices[0]):

        if index_id < 0:
            continue

        retrieved_chunks.append(chunks[index_id])

        item = metadata[index_id]
        source = item.get("source")

        if source:
            source_info = {
                "source": source
            }

            section = item.get("section")
            if section:
                source_info["section"] = section

            if source_info not in sources:
                sources.append(source_info)

    if not retrieved_chunks:
        return {
            "answer": (
                "The available knowledge base does not contain "
                "relevant information to answer this question."
            ),
            "sources": []
        }

    answer = generate_answer(question, retrieved_chunks, llm)

    return {
        "answer": answer,
        "sources": sources
    }


# ============================================================
# RESEARCH ASSISTANT INTERFACE
# ============================================================

def langchain_research(question):
    """
    LangChain-based research interface for the
    Weather Research Assistant.
    """

    return ask_weather_ai(question)


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    question = input(
        "\nAsk Weather Intelligence AI: "
    ).strip()

    if not question:
        print("Please enter a question.")

    else:

        print("\n" + "=" * 60)
        print("WEATHER INTELLIGENCE AI â€” LANGCHAIN RAG")
        print("=" * 60)

        print("\nUser Question:", question)

        answer = ask_weather_ai(question)

        print("\nLANGCHAIN RAG ANSWER")
        print("-" * 60)
        print(answer)
        print("-" * 60)