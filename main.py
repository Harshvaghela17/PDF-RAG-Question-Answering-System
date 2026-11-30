import os
import uuid

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from pydantic import BaseModel
class QuestionRequest(BaseModel):
    question: str
    pdf_id: str

from pdf_service import process_pdf

from vector_store import store_chunks, vector_store

from rag import ask_pdf

from database import SessionLocal, QuestionHistory

from memory import get_conversation_history

print("\n[MAIN] Starting PDF Reader application...")


app = FastAPI(
    title="PDF Reader and Question Answering System"
)


UPLOAD_FOLDER = "uploads"

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Question request model
class QuestionRequest(BaseModel):

    question: str

    pdf_id: str



# --------------------------------
# 2. PDF UPLOAD API
# --------------------------------

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    print("\n[UPLOAD] PDF upload started...")

    # Check file extension
    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    # Read uploaded file with size limit
    print("[UPLOAD] Reading uploaded PDF...")

    file_content = await file.read(MAX_FILE_SIZE + 1)

    if len(file_content) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="PDF size must be below 10 MB"
        )

    if not file_content.startswith(b"%PDF-"):

        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file"
        )

    # Generate unique PDF ID
    pdf_id = str(uuid.uuid4())

    file_path = os.path.join(
        UPLOAD_FOLDER,
        f"{pdf_id}.pdf"
    )

    # Save PDF
    print("[UPLOAD] Saving PDF to uploads folder...")

    with open(file_path, "wb") as f:

        f.write(file_content)

    try:

        # Step 1: Extract and split PDF
        print("[UPLOAD] Starting PDF extraction and chunking...")

        chunks = process_pdf(file_path)

        if not chunks:

            raise HTTPException(
                status_code=400,
                detail="No text found in PDF"
            )

        # Step 2: Generate embeddings and store
        print("[UPLOAD] Sending chunks to vector store...")

        ids = store_chunks(chunks, pdf_id)

        print("[UPLOAD] PDF processing completed successfully!")

        return {
            "message": "PDF uploaded successfully",
            "pdf_id": pdf_id,
            "total_chunks": len(chunks),
            "total_embeddings": len(ids)
        }

    except Exception as e:

        print(f"[UPLOAD ERROR] {str(e)}")

        if os.path.exists(file_path):

            os.remove(file_path)

        if isinstance(e, HTTPException):
            raise

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )



# --------------------------------
# 3. ASK QUESTION API
# --------------------------------

@app.post("/ask")
def ask_question(request: QuestionRequest):

    print("\n[QUESTION] New question received...")
    print(f"[QUESTION] {request.question}")

    db = SessionLocal()

    try:

        # Step 1: Load previous conversation
        print("\n[MEMORY] Loading conversation history...")

        chat_history_records = db.query(QuestionHistory).filter(
            QuestionHistory.pdf_id == request.pdf_id
        ).order_by(
            QuestionHistory.created_at.asc()
        ).all()

        chat_history = [
            {
                "question": item.question,
                "answer": item.answer
            }
            for item in chat_history_records
        ]

        print(f"[MEMORY] Total previous conversations: {len(chat_history)}")

        # Step 2: Send question and memory to RAG
        print("\n[QUESTION] Sending question and memory to RAG...")

        answer = ask_pdf(
            request.question,
            request.pdf_id,
            chat_history
        )

        # Step 3: Save new conversation
        print("\n[HISTORY] Saving new question and answer...")

        history = QuestionHistory(
            pdf_id=request.pdf_id,
            question=request.question,
            answer=answer
        )

        db.add(history)
        db.commit()
        db.refresh(history)

        print("[HISTORY] Conversation saved successfully!")

        # Step 4: Return final response
        print("\n[QUESTION] Final answer returned successfully!")

        return {
            "history_id": history.id,
            "question": request.question,
            "answer": answer,
            "source": "groq"
        }

    except Exception as e:

        db.rollback()

        print(f"[QUESTION ERROR] {str(e)}")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        db.close()


# --------------------------------
# 4. QUESTION HISTORY API
# --------------------------------

@app.get("/history")
def get_history(pdf_id: str = None):

    print("\n[HISTORY] Fetching question history...")

    db = SessionLocal()

    try:

        query = db.query(QuestionHistory)

        if pdf_id:

            query = query.filter(
                QuestionHistory.pdf_id == pdf_id
            )

        history = query.order_by(
            QuestionHistory.created_at.desc()
        ).all()

        print(f"[HISTORY] Total records found: {len(history)}")

        return [
            {
                "id": item.id,
                "pdf_id": item.pdf_id,
                "question": item.question,
                "answer": item.answer,
                "created_at": item.created_at
            }
            for item in history
        ]

    finally:

        db.close()


# --------------------------------
# 5. DELETE HISTORY API
# --------------------------------

@app.delete("/history/{history_id}")
def delete_history(history_id: int):

    print("\n[HISTORY] Deleting history record...")

    db = SessionLocal()

    try:

        record = db.get(
            QuestionHistory,
            history_id
        )

        if record is None:

            raise HTTPException(
                status_code=404,
                detail="History not found"
            )

        db.delete(record)

        db.commit()

        print("[HISTORY] History deleted successfully!")

        return {
            "message": "History deleted successfully"
        }

    finally:

        db.close()


# --------------------------------
# 6. DELETE PDF API
# --------------------------------

@app.delete("/delete-pdf/{pdf_id}")
def delete_pdf(pdf_id: str):

    print("\n[DELETE] Starting PDF deletion...")

    try:

        # Delete vectors belonging to this PDF
        print("[DELETE] Removing PDF embeddings from PostgreSQL...")

        vector_store.delete(
            filter={
                "pdf_id": {"$eq": pdf_id}
            }
        )

        # Delete original PDF
        file_path = os.path.join(
            UPLOAD_FOLDER,
            f"{pdf_id}.pdf"
        )

        if os.path.exists(file_path):

            print("[DELETE] Removing original PDF...")

            os.remove(file_path)

        print("[DELETE] PDF and associated vectors deleted!")

        return {
            "message": "PDF and its embeddings deleted successfully",
            "pdf_id": pdf_id
        }

    except Exception as e:

        print(f"[DELETE ERROR] {str(e)}")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


print("[MAIN] FastAPI application configured successfully!")