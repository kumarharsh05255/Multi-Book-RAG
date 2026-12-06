# 📚 Multi-Book RAG Assistant

A multi-document Retrieval-Augmented Generation (RAG) application that lets users upload PDF books, ask questions about their contents, and compare information across multiple books.

Built with **LangChain, ChromaDB, Sentence Transformers, FastAPI, Streamlit, and Groq**.

## ✨ Features

- **Multi-PDF Upload:** Upload and manage multiple PDF books through a Streamlit interface.
- **Semantic Search:** Retrieve relevant passages using Sentence Transformers embeddings and ChromaDB.
- **Persistent Vector Storage:** Store document embeddings locally so uploaded books remain available after restarting the backend.
- **Metadata Filtering:** Restrict retrieval to a specific book when its title is mentioned in a question.
- **Multi-Book Comparison:** Retrieve relevant passages separately from multiple explicitly mentioned books.
- **Context-Grounded Answers:** Generate answers using retrieved book content rather than relying on unsupported information.
- **Real-Time Streaming:** Display LLM responses progressively as they are generated.
- **Book Management:** Upload and delete books through the interface.

## 🏗️ Architecture

```mermaid
flowchart TD
    A["User"] --> B["Streamlit Frontend"]

    B -->|"PDF Upload / Questions"| C["FastAPI Backend"]

    C -->|"Upload PDF"| D["Document Ingestion"]

    D --> E["PyPDFLoader"]
    E --> F["RecursiveCharacterTextSplitter"]
    F --> G["HuggingFace Embeddings"]
    G --> H[("ChromaDB")]

    C -->|"Ask Question"| I["RAG Pipeline"]

    I --> J["Book Title Detection"]
    J --> K["Similarity Search"]
    K -->|"Metadata Filtering"| H

    H --> L["Retrieved Documents"]
    L --> M["Context Formatting"]
    M --> N["LangChain LCEL Chain"]
    N --> O["Groq LLM"]
    O --> P["Streaming Response"]
    P --> B
```

## 🧰 Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | Document processing, prompts, LLM integration, and LCEL chains |
| PyPDFLoader | Extract text and page metadata from PDF files |
| RecursiveCharacterTextSplitter | Split documents into overlapping chunks |
| Sentence Transformers | Generate text embeddings |
| ChromaDB | Store and retrieve vector embeddings |
| Groq | LLM inference |
| FastAPI | Backend API |
| Streamlit | Interactive frontend |
| Python-dotenv | Load environment variables |

## 📂 Project Structure

```text
Multi-Book-RAG/
│
├── app.py              # Streamlit frontend
├── main.py             # FastAPI backend and API endpoints
├── config.py           # Project configuration
├── ingest.py           # PDF ingestion and vector storage
├── rag.py              # Retrieval and answer generation
├── system_prompt.py    # System prompt for grounded answers
│
├── requirements.txt    # Python dependencies
├── .env.example        # Example environment variables
├── .gitignore
├── README.md
│
└── chroma_store/       # Locally persisted ChromaDB data (generated)
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kumarharsh05255/Multi-Book-RAG.git

cd Multi-Book-RAG
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it using Git Bash:

```bash
source .venv/Scripts/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using the example file:

```bash
cp .env.example .env
```

Add your Groq API key and model name:

```env
GROQ_API_KEY=your_groq_api_key
MODEL_NAME=llama-3.3-70b-versatile
```

Replace the placeholder with your actual API key.

**Note:** Never commit your `.env` file or expose your API key publicly.

## ▶️ Running the Application

The application uses two separate processes: FastAPI for the backend and Streamlit for the frontend.

### Terminal 1 — Start FastAPI

Activate the virtual environment and run:

```bash
uvicorn main:app --reload
```

Backend:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### Terminal 2 — Start Streamlit

Activate the same virtual environment and run:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

## 💬 How to Use

1. Open the Streamlit application.
2. Upload one or more PDF books using the file uploader.
3. Click **Upload Books** and wait for document processing and indexing to finish.
4. View uploaded books in the book management section.
5. Ask questions about individual books or information across multiple uploaded books.
6. Mention multiple book titles explicitly when asking comparison questions.
7. View answers as they stream into the chat interface.
8. Delete books you no longer need from the uploaded-books section.

### Example Questions

**Question about a specific book:**

> Who is Griffin, and what role does he play in The Invisible Man?

**Question without mentioning a book title:**

> Who is the main character, and what is his biggest discovery?

**Comparison across books:**

> Compare the main characters of The Invisible Man and Gulliver's Travels.

**Question outside the uploaded content:**

> What is the population of Tokyo?

The assistant is designed to acknowledge when the retrieved book content does not provide enough information.

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Check backend status |
| GET | `/books` | Retrieve uploaded book names |
| POST | `/books` | Upload and process a PDF |
| DELETE | `/books/{filename}` | Delete a book and its stored chunks |
| POST | `/ask_stream` | Ask a question and receive a streamed answer |

### Asking a Question

**POST** `/ask_stream`

Request body:

```json
{
  "question": "Who is Griffin?"
}
```

The endpoint returns a plain-text streaming response.

## 🔍 RAG Pipeline

The application follows a standard Retrieval-Augmented Generation workflow.

### 1. Document Ingestion

- PDFs are loaded using LangChain's `PyPDFLoader`.
- Documents are split using `RecursiveCharacterTextSplitter`.
- Each chunk retains metadata such as source filename, page number, and chunk index.
- `HuggingFaceEmbeddings` generates vector representations.
- Chunks and embeddings are stored in a persistent ChromaDB collection.

### 2. Retrieval

- The user's question is checked for explicitly mentioned uploaded book titles.
- If one title is detected, retrieval is restricted using the `source` metadata filter.
- If multiple titles are detected, a separate similarity search is performed for each book.
- If no title is detected, similarity search runs across all uploaded books.

### 3. Answer Generation

- Retrieved passages are formatted into a context.
- A `ChatPromptTemplate` combines the system instructions, retrieved context, and user question.
- The prompt is passed through a LangChain LCEL chain:

```python
rag_chain = prompt | llm | StrOutputParser()
```

- Groq generates the answer using the retrieved context.
- The response is streamed through FastAPI to Streamlit.

## ⚙️ Key Configuration

The main settings are defined in `config.py`.

| Setting | Current value | Purpose |
|---|---:|---|
| Embedding model | `all-MiniLM-L6-v2` | Generate text embeddings |
| Chunk size | 1000 characters | Maximum chunk size |
| Chunk overlap | 200 characters | Preserve context between chunks |
| Top K | 5 | Number of chunks retrieved per search |
| Max answer tokens | 500 | Maximum configured answer length |
| Temperature | 0.2 | Control LLM response randomness |

## ⚠️ Current Limitations

- Book-title detection requires an explicitly mentioned title and does not support spelling correction.
- Comparison retrieval depends on the user mentioning the exact titles of the books.
- Similarity search retrieves the nearest available chunks; it does not currently apply a similarity-score threshold.
- Answers are limited to information available in the uploaded documents.
- Scanned PDFs without extractable text may require OCR processing.

## 🔐 Data and Storage

- Uploaded book embeddings are persisted locally in `chroma_store/`.
- Restarting the backend does not remove previously indexed books.
- The `.env` file contains private credentials and must remain local.
- The vector database is generated locally and is excluded from Git.

## 🚀 Future Improvements

- Fuzzy matching for book-title detection.
- Similarity-score thresholding.
- Improved retrieval evaluation.
- OCR support for scanned PDFs.
- Better source attribution and citation formatting.

---

**Built as a hands-on project to explore LangChain, RAG, semantic retrieval, vector databases, LLM integration, and streaming applications.**