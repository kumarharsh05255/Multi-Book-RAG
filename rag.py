
import re
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import (
    GROQ_API_KEY,
    MODEL_NAME,
    TOP_K,
    MAX_ANSWER_TOKENS,
    TEMPERATURE,
)
from ingest import vector_store, list_books
from system_prompt import SYSTEM_PROMPT


llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model=MODEL_NAME,
    temperature=TEMPERATURE,
    max_tokens=MAX_ANSWER_TOKENS,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        """
Retrieved context:

{context}

Question:
{question}

Answer:
""",
    ),
])

rag_chain = prompt | llm | StrOutputParser()


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def find_book_titles(question: str) -> list[str]:
    normalized_question = f" {normalize_text(question)} "
    matched_books = []

    for filename in list_books():
        title = Path(filename).stem
        normalized_title = normalize_text(title)

        if normalized_title and f" {normalized_title} " in normalized_question:
            matched_books.append(filename)

    return matched_books


def retrieve_documents(question: str):
    matched_books = find_book_titles(question)

    # If multiple book titles are mentioned, retrieve from each book separately.
    if len(matched_books) > 1:
        documents = []

        for book_name in matched_books:
            book_documents = vector_store.similarity_search(
                query=question,
                k=TOP_K,
                filter={"source": book_name},
            )
            documents.extend(book_documents)

        return documents

    # If one book title is mentioned, restrict retrieval to that book.
    if len(matched_books) == 1:
        return vector_store.similarity_search(
            query=question,
            k=TOP_K,
            filter={"source": matched_books[0]},
        )

    # If no title is mentioned, search across all uploaded books.
    return vector_store.similarity_search(
        query=question,
        k=TOP_K,
    )


def format_context(documents) -> str:
    context_parts = []

    for document in documents:
        source = document.metadata.get("source", "Unknown book")
        page = document.metadata.get("page")

        if isinstance(page, int):
            page = page + 1
            source_info = f"{source}, page {page}"
        else:
            source_info = source

        context_parts.append(
            f"Source: {source_info}\n"
            f"Content: {document.page_content}"
        )

    return "\n\n".join(context_parts)


def stream_answer(question: str):
    documents = retrieve_documents(question)

    if not documents:
        yield "I couldn't find relevant information in the uploaded books."
        return

    context = format_context(documents)

    for token in rag_chain.stream({
        "context": context,
        "question": question,
    }):
        if token:
            yield token
