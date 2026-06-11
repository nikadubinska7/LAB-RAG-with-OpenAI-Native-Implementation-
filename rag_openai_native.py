import os
from pathlib import Path
from typing import List, Dict

import numpy as np
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from PyPDF2 import PdfReader


# -----------------------------
# Configuration
# -----------------------------

CHUNK_SIZE = 300
CHUNK_OVERLAP = 60
DATA_DIR = Path("data")

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 3


# -----------------------------
# OpenAI Client Setup
# -----------------------------

def create_openai_client() -> OpenAI:
    """
    Load the OpenAI API key from .env and create an OpenAI client.
    """
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY was not found. Add it to your .env file."
        )

    return OpenAI(api_key=api_key)


# -----------------------------
# Document Loading
# -----------------------------

def load_txt_file(file_path: Path) -> str:
    """
    Load text from a .txt file.
    """
    return file_path.read_text(encoding="utf-8")


def load_pdf_file(file_path: Path) -> str:
    """
    Load text from a PDF file.
    """
    reader = PdfReader(str(file_path))
    pages = []

    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)

    return "\n".join(pages)


def load_documents(data_dir: Path) -> List[Dict[str, str]]:
    """
    Load supported documents from the data folder.

    Returns:
        [
            {
                "source": "filename.txt",
                "text": "document text..."
            }
        ]
    """
    documents = []

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data folder not found: {data_dir}. Create it and add .txt or .pdf files."
        )

    for file_path in data_dir.iterdir():
        if file_path.suffix.lower() == ".txt":
            text = load_txt_file(file_path)
        elif file_path.suffix.lower() == ".pdf":
            text = load_pdf_file(file_path)
        else:
            continue

        if text.strip():
            documents.append(
                {
                    "source": file_path.name,
                    "text": text.strip(),
                }
            )

    return documents


# -----------------------------
# Chunking
# -----------------------------

def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """
    Count tokens in a text string.
    """
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(text))


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    encoding_name: str = "cl100k_base",
) -> List[str]:
    """
    Split text into overlapping token-based chunks.

    Token-based chunking is better than character-based chunking because
    OpenAI models process text as tokens, not characters.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    encoding = tiktoken.get_encoding(encoding_name)
    tokens = encoding.encode(text)

    chunks = []
    start = 0

    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk = encoding.decode(chunk_tokens)

        if chunk.strip():
            chunks.append(chunk.strip())

        start += chunk_size - chunk_overlap

    return chunks


def prepare_chunks(documents: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Convert loaded documents into source-tracked chunks.
    """
    all_chunks = []

    for document in documents:
        chunks = chunk_text(document["text"])

        for index, chunk in enumerate(chunks, start=1):
            all_chunks.append(
                {
                    "chunk_id": f"{document['source']}_chunk_{index}",
                    "source": document["source"],
                    "text": chunk,
                    "token_count": count_tokens(chunk),
                }
            )

    return all_chunks


# -----------------------------
# Embeddings
# -----------------------------

def get_embeddings_batch(
    client: OpenAI,
    texts: List[str],
    model: str = EMBEDDING_MODEL,
    batch_size: int = 100,
) -> List[List[float]]:
    """
    Generate embeddings in batches for efficiency.

    Each text chunk becomes one vector.
    """
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        response = client.embeddings.create(
            model=model,
            input=batch,
        )

        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

        print(f"Processed embeddings: {min(i + batch_size, len(texts))}/{len(texts)}")

    return all_embeddings


def add_embeddings_to_chunks(
    client: OpenAI,
    chunks: List[Dict[str, str]],
) -> List[Dict]:
    """
    Add an OpenAI embedding vector to each chunk record.
    """
    if not chunks:
        return []

    texts = [chunk["text"] for chunk in chunks]
    embeddings = get_embeddings_batch(client, texts)

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):
        embedded_chunks.append(
            {
                **chunk,
                "embedding": embedding,
            }
        )

    return embedded_chunks


# -----------------------------
# Vector Search
# -----------------------------

def cosine_similarity(vector_a: List[float], vector_b: List[float]) -> float:
    """
    Calculate cosine similarity between two vectors.

    Higher score means the vectors are more semantically similar.
    """
    a = np.array(vector_a)
    b = np.array(vector_b)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def get_query_embedding(
    client: OpenAI,
    query: str,
    model: str = EMBEDDING_MODEL,
) -> List[float]:
    """
    Generate an embedding vector for the user's query.
    """
    response = client.embeddings.create(
        model=model,
        input=query,
    )

    return response.data[0].embedding


def search_relevant_chunks(
    client: OpenAI,
    query: str,
    embedded_chunks: List[Dict],
    top_k: int = 3,
) -> List[Dict]:
    """
    Find the top-k chunks most relevant to the user's query.
    """
    if not embedded_chunks:
        return []

    query_embedding = get_query_embedding(client, query)

    scored_chunks = []

    for chunk in embedded_chunks:
        score = cosine_similarity(query_embedding, chunk["embedding"])

        scored_chunks.append(
            {
                **chunk,
                "similarity_score": score,
            }
        )

    scored_chunks.sort(
        key=lambda item: item["similarity_score"],
        reverse=True,
    )

    return scored_chunks[:top_k]


# -----------------------------
# RAG Answer Generation
# -----------------------------

def format_context(retrieved_chunks: List[Dict]) -> str:
    """
    Format retrieved chunks into a context block for the chat model.

    Each chunk keeps its source and chunk ID so the model can cite them.
    """
    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Source {index}]\n"
            f"File: {chunk['source']}\n"
            f"Chunk ID: {chunk['chunk_id']}\n"
            f"Similarity score: {chunk['similarity_score']:.4f}\n"
            f"Text:\n{chunk['text']}"
        )

    return "\n\n---\n\n".join(context_parts)


def generate_answer(
    client: OpenAI,
    question: str,
    retrieved_chunks: List[Dict],
    model: str = CHAT_MODEL,
) -> str:
    """
    Generate an answer using the retrieved context.
    """
    context = format_context(retrieved_chunks)

    system_prompt = """
You are a careful RAG assistant.

Answer the user's question using only the provided context.
If the context does not contain enough information, say that the documents do not provide enough information.
Include citations using the source labels, for example: [Source 1], [Source 2].
Keep the answer clear and concise.
""".strip()

    user_prompt = f"""
Question:
{question}

Context:
{context}
""".strip()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content


def rag_query(
    client: OpenAI,
    question: str,
    embedded_chunks: List[Dict],
    top_k: int = TOP_K,
) -> Dict:
    """
    Complete RAG pipeline:
    - retrieve relevant chunks
    - generate an answer from retrieved context
    - return answer and source metadata
    """
    retrieved_chunks = search_relevant_chunks(
        client=client,
        query=question,
        embedded_chunks=embedded_chunks,
        top_k=top_k,
    )

    answer = generate_answer(
        client=client,
        question=question,
        retrieved_chunks=retrieved_chunks,
    )

    sources = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        sources.append(
            {
                "source_label": f"Source {index}",
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "similarity_score": chunk["similarity_score"],
                "preview": chunk["text"][:250],
            }
        )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }


# -----------------------------
# Main Program for Step 4
# -----------------------------

def main() -> None:
    """
    Step 4 test:
    - Create OpenAI client
    - Load documents
    - Chunk documents
    - Generate embeddings
    - Ask RAG questions
    - Print answers with source tracking
    """
    client = create_openai_client()

    documents = load_documents(DATA_DIR)
    chunks = prepare_chunks(documents)
    embedded_chunks = add_embeddings_to_chunks(client, chunks)

    print("OpenAI client created successfully.")
    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Embedded chunks: {len(embedded_chunks)}")

    if not embedded_chunks:
        print("\nNo chunks were embedded.")
        print("Add at least one .txt or .pdf file inside the data/ folder.")
        return

    example_questions = [
        "What is RAG?",
        "Why is chunking important in RAG?",
        "What are the main stages of a RAG pipeline?",
    ]

    for question in example_questions:
        print("\n" + "=" * 80)

        result = rag_query(
            client=client,
            question=question,
            embedded_chunks=embedded_chunks,
        )

        print(f"Question: {result['question']}")
        print("\nAnswer:")
        print(result["answer"])

        print("\nSources used:")
        for source in result["sources"]:
            print(
                f"- [{source['source_label']}] "
                f"{source['source']} | "
                f"{source['chunk_id']} | "
                f"score={source['similarity_score']:.4f}"
            )


if __name__ == "__main__":
    main()