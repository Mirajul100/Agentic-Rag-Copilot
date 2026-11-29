# Agentic RAG Copilot

A FastAPI chat application for answering questions using uploaded university documents, with optional public web search when internal evidence is insufficient. Answers include source labels and evidence excerpts. The browser interface supports streamed responses, follow-up questions, conversation memory, and mathematical notation.

## How it works

For each chat message, the LangGraph workflow:

1. Routes the message and resolves follow-up references using recent conversation history.
2. Searches the private Pinecone knowledge base and grades the retrieved evidence.
3. Answers from the knowledge base when the evidence is sufficient.
4. If evidence is weak, decides whether public web search could help. Tavily is called only when it is useful for public or current information. Private DIU policy and account-specific questions do not go to web search.
5. Grades any web evidence before using it to answer.

The browser sends a persistent conversation ID so follow-up messages can refer to recent turns. The last 10 turns are loaded from SQLite and included as context. Start a fresh conversation with **New question**.

## Requirements

- Python 3.10 or newer
- A Google Gemini API key
- A Pinecone API key and index access
- A Tavily API key if you want external web search

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/Mirajul100/Agentic-Rag-Copilot.git
cd Agentic-Rag-Copilot
```

Create and activate a virtual environment.

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
TAVILY_API_KEY=your_tavily_api_key
ADMIN_PASSWORD=choose_a_password_for_uploads
```

`GEMINI_API_KEY` and `PINECONE_API_KEY` are required for knowledge-base questions and document indexing. `TAVILY_API_KEY` is needed only when the workflow decides public search can help. `ADMIN_PASSWORD` is required to upload documents through the web app.

The app can create the configured Pinecone index on first use. Its default name, namespace, and embedding dimensions are set by the configuration below. If an index already exists, its dimension must match the selected embedding model.

### Settings

All settings can be provided as environment variables. Defaults are read from `app/core/config.py`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `Agentic RAG Copilot` | Application name shown by the health endpoint |
| `APP_ENV` | `development` | Environment label |
| `GEMINI_API_KEY` | Empty | Gemini chat and embedding credentials |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Chat model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Embedding model |
| `GEMINI_EMBEDDING_REQUESTS_PER_MINUTE` | `80` | Embedding request pacing limit |
| `GEMINI_TEMPERATURE` | `0` | Chat model temperature |
| `PINECONE_API_KEY` | Empty | Pinecone credentials |
| `PINECONE_INDEX_NAME` | `document-support-rag` | Pinecone index |
| `PINECONE_NAMESPACE` | `document-support-kb` | Namespace used for document chunks |
| `TOP_K` | `5` | Number of retrieved chunks |
| `MAX_RETRIES` | `3` | Maximum weak-evidence search retries |
| `TAVILY_API_KEY` | Empty | Tavily web search credentials |
| `ADMIN_PASSWORD` | Empty | Password required for document uploads |
| `AUDIT_DB_PATH` | `data/audit.db` | SQLite database for audit records and conversation memory |
| `UPLOAD_DIR` | `uploads` | Temporary upload directory |
| `SAMPLE_DOCS_DIR` | `data/information_kb` | Folder read by the sample ingestion script |

## Add knowledge documents

To index documents in the sample folder, put supported files in `data/information_kb` and run:

```bash
python ingest_sample_kb.py
```

The web app can also index a single document using **Add a document**. Supported formats are PDF, DOCX, TXT, Markdown, CSV, and XLSX. Uploads must be at most 25 MB and contain readable text. The upload endpoint requires the `admin-key` header, supplied by the app's upload dialog.

Gemini embedding requests are paced to the configured requests-per-minute limit. If the embedding quota is exhausted, the upload endpoint returns HTTP 429; wait for the quota window to reset and retry.

## Run the application

```bash
python run.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser. The interface streams responses over server-sent events. MathJax is loaded from jsDelivr to render TeX notation in answers, so math rendering requires internet access in the browser.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Returns application health and name |
| `POST` | `/api/chat` | Returns a complete answer as JSON |
| `POST` | `/api/chat/stream` | Streams answer tokens, workflow steps, citations, and timing events as SSE |
| `POST` | `/api/ingest` | Authenticated document upload and indexing |

Chat requests accept a question and an optional UUID conversation ID:

```json
{
  "question": "How do I reset my university account password?",
  "session_id": "a2fb7b9d-0341-4b2a-a191-8aa5080cc194"
}
```

If `session_id` is omitted, the API creates a new ID, so pass the same ID on later requests to use conversation memory. `/api/chat/stream` returns `text/event-stream` events for tokens, progress, traces, citations, and node timings.

## Conversation memory and data

Conversation turns and audit records share the SQLite database at `AUDIT_DB_PATH`. The app recalls up to 10 turns for a conversation. In the browser, the conversation ID is stored in local storage; **New question** creates a different ID. Existing database records are not automatically deleted. Remove the configured SQLite database file if you want to clear stored conversations and audit history.

The database stores the user's question and the assistant's answer. Treat the database and its backups as conversation data. The `.env` file contains credentials and should not be committed.

## Latency information

Each LangGraph node logs its duration at INFO level. The streamed UI shows the total workflow node time in the answer process summary; hover over the summary to inspect per-node timings. The total is the sum of workflow node durations and does not include all browser rendering or network time.

## Project structure

```text
app/
  api/routes.py         FastAPI health, chat, streaming, and upload endpoints
  core/config.py        Environment-backed settings
  rag/work_flow.py      LangGraph routing, retrieval, grading, and answer generation
  rag/state.py          Workflow state and structured LLM outputs
  rag/memory.py         SQLite conversation history
  rag/vector_store.py   Gemini embeddings and Pinecone vector store
  services/ingestion.py Document loading and chunking
  services/audit.py     SQLite audit records
static/                 Browser JavaScript and CSS
templates/index.html    Chat interface
data/information_kb/    Default folder for sample knowledge documents
```

## Technology

- Python and FastAPI
- LangGraph and LangChain
- Google Gemini for chat and embeddings
- Pinecone for vector search
- Tavily for optional public web search
- SQLite for audit records and conversation memory
