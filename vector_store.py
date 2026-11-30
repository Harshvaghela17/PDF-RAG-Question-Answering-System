from langchain_postgres import PGVector

from embeddings import embedding_model

from config import DATABASE_URL


print("\n[VECTOR STORE] Initializing PostgreSQL vector store...")


vector_store = PGVector(
    embeddings=embedding_model,

    collection_name="pdf_documents",

    connection=DATABASE_URL,

    use_jsonb=True
)


print("[VECTOR STORE] Vector store initialized successfully!")


def store_chunks(chunks, pdf_id):

    print("\n[VECTOR STORE] Starting embedding storage...")

    print(f"[VECTOR STORE] PDF ID: {pdf_id}")

    print(f"[VECTOR STORE] Total chunks: {len(chunks)}")

    # Add PDF ID to metadata
    print("[VECTOR STORE] Adding PDF metadata...")

    for chunk in chunks:

        chunk.metadata["pdf_id"] = pdf_id

    # Generate embeddings and store
    print("[VECTOR STORE] Generating embeddings and saving to PostgreSQL...")

    ids = vector_store.add_documents(chunks)

    print(f"[VECTOR STORE] Total vectors saved: {len(ids)}")

    print("[VECTOR STORE] Storage completed successfully!")

    return ids