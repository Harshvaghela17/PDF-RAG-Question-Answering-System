# PDF RAG Question Answering System

A PDF-based Question Answering System that allows users to upload PDF documents and ask questions about their content using Retrieval-Augmented Generation (RAG).

Built using FastAPI, LangChain, Groq LLM, HuggingFace Embeddings, PostgreSQL, and PGVector.

## Features

- Upload PDF documents through FastAPI.
- Extract text and split it into smaller chunks.
- Generate embeddings using HuggingFace.
- Store document embeddings in PostgreSQL using PGVector.
- Ask questions about uploaded PDF documents.
- Retrieve relevant PDF content using similarity search.
- Generate answers using Groq LLM.
- Maintain conversation history in PostgreSQL.
- Retrieve previous questions and answers.
- Delete uploaded PDFs and their embeddings.
- PDF-only answering to avoid unsupported external information.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| FastAPI | REST API development |
| LangChain | RAG pipeline |
| Groq LLM | Answer generation |
| HuggingFace | Text embeddings |
| PostgreSQL | Database |
| PGVector | Vector storage and similarity search |
| PyPDF | PDF text extraction |

## Project Workflow

1. Upload a PDF.
2. Extract text from the PDF.
3. Split text into chunks.
4. Generate embeddings.
5. Store embeddings in PostgreSQL using PGVector.
6. Receive a user question.
7. Retrieve relevant PDF chunks.
8. Generate an answer using Groq.
9. Save question and answer history in PostgreSQL.
10. Return the answer through FastAPI.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/upload-pdf` | Upload and process a PDF |
| POST | `/ask` | Ask questions about a PDF |
| GET | `/history` | Retrieve conversation history |
| DELETE | `/history/{history_id}` | Delete a history record |
| DELETE | `/delete-pdf/{pdf_id}` | Delete a PDF and its embeddings |

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/PDF-RAG-Question-Answering-System.git
```

Move into the project folder:

```bash
cd PDF-RAG-Question-Answering-System
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
DATABASE_URL=your_postgresql_database_url
GROQ_API_KEY=your_groq_api_key
```

Run the FastAPI application:

```bash
uvicorn main:app --reload
```

Open API documentation:

```text
http://127.0.0.1:8000/docs
```

## Security

- Keep `.env` out of GitHub.
- Never upload API keys or database passwords.
- Add `.env`, virtual environments, and uploaded private PDFs to `.gitignore`.

## Project Goal

To build a document-based AI assistant that answers user questions using information retrieved from uploaded PDF documents, with persistent conversation history and vector search.
