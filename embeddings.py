from langchain_huggingface import HuggingFaceEmbeddings


print("\n[EMBEDDINGS] Loading HuggingFace model...")


embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


print("[EMBEDDINGS] HuggingFace model loaded successfully!")