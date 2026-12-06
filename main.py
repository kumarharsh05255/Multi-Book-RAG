
import uvicorn

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ingest import ingest_book, list_books, delete_book
from rag import stream_answer


app = FastAPI(
    title="Book RAG Assistant",
    description="Multi-book question answering using LangChain and RAG.",
    version="2.0.0",
)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1)


@app.get("/")
def home():
    return {
        "message": "Book RAG Backend is running."
    }


@app.get("/books")
def get_books():
    """Return the names of all uploaded books."""

    return {
        "books": list_books()
    }


@app.post("/books")
async def upload_book(file: UploadFile = File(...)):
    """Upload a PDF and index its contents."""

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file.",
        )

    pdf_bytes = await file.read()

    if not pdf_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF is empty.",
        )

    try:
        chunk_count = ingest_book(
            file.filename,
            pdf_bytes,
        )

        return {
            "message": "Book uploaded successfully.",
            "filename": file.filename,
            "chunks": chunk_count,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process the PDF: {error}",
        )


@app.delete("/books/{filename}")
def remove_book(filename: str):
    """Delete a book and its chunks from ChromaDB."""

    if filename not in list_books():
        raise HTTPException(
            status_code=404,
            detail="Book not found.",
        )

    delete_book(filename)

    return {
        "message": "Book deleted successfully.",
        "filename": filename,
    }


@app.post("/ask_stream")
def ask_stream(request: QuestionRequest):
    """Retrieve relevant book content and stream the answer."""

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    return StreamingResponse(
        stream_answer(question),
        media_type="text/plain",
    )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
