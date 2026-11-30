
from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_pdf(file_path):

    print("\n[PDF PROCESSOR] Starting PDF processing...")

    # Step 1: Load PDF
    print("[PDF PROCESSOR] Loading PDF...")

    loader = PyPDFLoader(file_path)
    # Step 2: Extract text
    print("[PDF PROCESSOR] Extracting PDF text...")

    documents = loader.load()

    print(f"[PDF PROCESSOR] Total pages: {len(documents)}")

    # Step 3: Split text
    print("[PDF PROCESSOR] Splitting text into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    print(f"[PDF PROCESSOR] Total chunks created: {len(chunks)}")

    print("[PDF PROCESSOR] PDF processing completed!")

    return chunks
