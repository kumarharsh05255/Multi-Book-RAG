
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


# Initialize the Groq model.
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model=MODEL_NAME,
    temperature=TEMPERATURE,
    max_tokens=MAX_ANSWER_TOKENS,
)

# Define the prompt using LangChain's prompt template.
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

# LCEL pipeline: Prompt -> LLM -> String output.
rag_chain = prompt | llm | StrOutputParser()


def normalize_text(text: str) -> str:
    """Normalize text to make book-title matching easier."""

    return re.sub(
        r"[^a-z0-9]+",
        " ",
        text.lower(),
    ).strip()


def find_book_title(question: str) -> str | None:
    """Detect whether the question explicitly mentions an uploaded book."""

    normalized_question = f" {normalize_text(question)} "

    for filename in list_books():
        title = Path(filename).stem
        normalized_title = normalize_text(title)

        if (
            normalized_title
            and f" {normalized_title} " in normalized_question
        ):
            return filename

    return None


def retrieve_documents(question: str):
    """Retrieve relevant chunks from one book or across all books."""

    book_name = find_book_title(question)

    search_filter = None

    if book_name:
        search_filter = {"source": book_name}

    documents = vector_store.similarity_search(
        query=question,
        k=TOP_K,
        filter=search_filter,
    )

    return documents


def format_context(documents) -> str:
    """Format retrieved documents with their source information."""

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
    """Retrieve context and stream a grounded answer from Groq."""

    documents = retrieve_documents(question)

    if not documents:
        yield "I couldn't find relevant information in the uploaded books."
        return

    context = format_context(documents)

    # Stream the response from the LCEL pipeline.
    for token in rag_chain.stream({
        "context": context,
        "question": question,
    }):
        if token:
            yield token
