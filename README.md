# URL-Answers — AI Research Tool

A full-stack Retrieval-Augmented Generation (RAG) web application that lets users paste web URLs, index their content into a vector database, and have grounded, streaming AI conversations about the sources.

---

## Features

- **URL-Based Research Sessions:** Scrapes one or more web pages per chat, chunks text (`chunk_size=1500`, `chunk_overlap=100`), and indexes them into dedicated per-chat Qdrant collections.
- **API-Driven Embeddings & Reranking:** Uses **Jina Embeddings** (`jina-embeddings-v2-base-en`, 768 dimensions) and **Cohere Rerank** (`rerank-v4.0-fast`) to keep backend memory footprint lightweight without loading local PyTorch/Transformers runtimes.
- **Grounded Streaming Responses:** Streams answers token-by-token via **Groq** (`openai/gpt-oss-20b`, `temperature=0`) using strict context-grounding rules and explicit refusal when answers aren't supported by retrieved sources.
- **Conversational Memory:** Stores chat sessions, source URLs, and message history in **Firebase Firestore**, passing the last 6 messages as conversation context for follow-up questions and auto-titling chats from the first user query.
- **Firebase Authentication:** Secures all backend endpoints using Firebase ID tokens (`Authorization: Bearer <token>`).
- **Chat Management:** Create chats from URLs, list saved chats, load full conversation history, and delete chats (cleaning up both Firestore documents and the corresponding Qdrant collection).
- **Evaluation Suite:** Includes retrieval benchmarks (Dense vs. Hybrid BM25+RRF vs. Cohere Reranker) and generation quality metrics across a 50-question evaluation dataset.
- **Observability & Containerization:** Built-in RSS memory logging (`psutil`) and stage-by-stage latency logging (`LoadURLs`, `Chunking`, `Embedding+Qdrant`, `Dense`, `Rerank`, `TTFT`, `LLMTotal`), plus a production `Dockerfile`.

---

## System Architecture

```text
User Browser (frontend/index.html + script.js + style.css)
   │
   ├──► Firebase Authentication (Email/Password sign-in & ID token)
   │
   ▼  HTTP + Bearer Token
FastAPI Backend (backend/app/main.py)
   │
   ├──► Auth & Persistence
   │      ├── auth.py (Firebase Admin ID token verification)
   │      └── database.py (Firebase Firestore: users/{uid}/chats/{chat_id})
   │
   ├──► Ingestion Pipeline (/process_urls)
   │      └── WebBaseLoader ─► RecursiveCharacterTextSplitter ─► JinaEmbeddings ─► Qdrant Cloud
   │
   └──► RAG Query Pipeline (/chat, StreamingResponse)
          └── Qdrant Dense Retrieval (top-10)
                 ─► Cohere Reranker (rerank-v4.0-fast, top-4)
                 ─► Groq LLM (openai/gpt-oss-20b, streamed)
```

---

## Tech Stack

### Frontend
- HTML5, CSS3, Vanilla JavaScript
- Firebase Web Authentication

### Backend
- **Framework:** FastAPI, Uvicorn (`python-3.10.11`)
- **Orchestration:** LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-groq`, `langchain-qdrant`, `langchain-text-splitters`)
- **LLM:** Groq (`openai/gpt-oss-20b`)
- **Embeddings:** Jina AI (`jina-embeddings-v2-base-en`, 768-dim cosine similarity)
- **Reranker:** Cohere (`rerank-v4.0-fast`)
- **Vector Database:** Qdrant (`qdrant-client`)
- **Auth & Database:** Firebase Admin SDK & Cloud Firestore
- **Containerization:** Docker (`python:3.10-slim`)

---

## Project Structure

```text
AI-research-tool(FullStack AI)/
│
├── backend/
│   ├── app/
│   │   ├── auth.py               # Firebase Bearer token verification
│   │   ├── database.py           # Firestore CRUD for chats & messages
│   │   ├── firebase_config.py    # Firebase Admin initialization (file or env JSON)
│   │   ├── hybrid_retriever.py   # Dense + BM25Okapi + RRF fusion module
│   │   ├── main.py               # FastAPI app, routes, CORS, memory logging
│   │   ├── rag_chain.py          # Ingestion, Qdrant retrieval, Groq streaming
│   │   └── reranker.py           # Cohere rerank-v4.0-fast integration
│   │
│   ├── evaluation/
│   │   ├── build_eval_db.py      # Builds evaluation Qdrant collection
│   │   ├── dataset.json          # 50-question evaluation dataset
│   │   ├── retrieval/            # Dense, Hybrid, and Reranker eval scripts & results
│   │   └── generation/           # Generation evaluation scripts, rubrics & scores
│   │
│   ├── Dockerfile                # Production container definition (port 8000)
│   ├── requirements.txt          # Lean Python dependencies
│   └── runtime.txt               # Python runtime version (python-3.10.11)
│
├── frontend/
│   ├── index.html                # Login screen & ChatGPT-style research UI
│   ├── script.js                 # Auth, streaming fetch, chat state management
│   └── style.css                 # Application styling
│
└── README.md
```

---

## How It Works

1. **Authentication:** Users sign up or log in on the frontend via Firebase Authentication. Every backend request includes `Authorization: Bearer <idToken>`, which `verify_token()` validates to extract the user's `uid`.
2. **URL Ingestion (`POST /process_urls`):**
   - Loads web content using `WebBaseLoader`.
   - Splits documents into chunks (`1500` chars, `100` overlap) and tags each chunk with `chunk_id`.
   - Releases raw `docs` from memory (`del docs; gc.collect()`).
   - Creates a Qdrant collection named after the generated `chat_id` (768-dim, Cosine distance) and uploads embeddings in batches of `75` using `JinaEmbeddings`.
   - Saves the chat record (`urls`, `messages: []`, `title: null`) in Firestore.
3. **Question Answering (`POST /chat`):**
   - Loads the last 6 messages from Firestore as `history` and immediately saves the new user message.
   - Retrieves top-10 candidate chunks from Qdrant and reranks them down to the top-4 using Cohere `rerank-v4.0-fast`.
   - Streams the grounded answer from Groq (`openai/gpt-oss-20b`) as `text/plain` via `StreamingResponse`, then persists the complete assistant response to Firestore.
4. **Chat Deletion (`DELETE /chat/{chat_id}`):** Deletes the chat document from Firestore and removes its collection from Qdrant.

---

## Evaluation Benchmarks

Benchmarked across a **50-question evaluation set** in [`backend/evaluation/`](backend/evaluation/):

### Retrieval Comparison (`k=1..10`)

| Metric | Dense (Qdrant) | Hybrid (Dense + BM25 + RRF) | Dense + Cohere Reranker |
| :--- | :---: | :---: | :---: |
| **Hit@1** | 64% | 60% | **86%** |
| **Hit@3** | **92%** | 70% | 90% |
| **Hit@5** | 92% | 78% | **94%** |
| **Hit@10** | 94% | 84% | 94% |
| **MRR** | 0.7733 | 0.6690 | **0.8900** |
| **Precision@10** | 30.8% | **32.2%** | 30.8% |
| **NDCG@10** | 0.7768 | — | **0.8551** |

### Generation Quality (50 Questions, 0–2 Rubric Scaled to %)

- **Correctness:** 74.0% *(includes benchmark abstention / context-conflict cases)*
- **Faithfulness:** 93.0%
- **Answer Relevancy:** 98.0%
- **Context Utilization:** 91.0%
- **Overall Mean Score:** **89.0%**

---

## Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/kadityapranihith/url-answers-fullstack-ai-app-.git
cd "AI-research-tool(FullStack AI)"
```

### 2. Backend Setup

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment & Firebase

Create `backend/.env`:

```env
GROQ_API_KEY=your_groq_api_key
JINA_API_KEY=your_jina_api_key
QDRANT_URL=your_qdrant_cluster_url
QDRANT_API_KEY=your_qdrant_api_key
COHERE_API_KEY=your_cohere_api_key
```

**Firebase Admin Credentials** (choose one method used by `backend/app/firebase_config.py`):
- Place your service account JSON at `backend/app/firebase_key.json`, **or**
- Set the `FIREBASE_CREDENTIALS` environment variable containing the JSON string (recommended for containerized/cloud deployments).

### 4. Run the Backend

**Local development:**

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**With Docker:**

```bash
cd backend
docker build -t url-answers-backend .
docker run -p 8000:8000 --env-file .env -e FIREBASE_CREDENTIALS='...' url-answers-backend
```

Backend runs at `http://localhost:8000`.

### 5. Run the Frontend

Update `API_BASE_URL` in [`frontend/script.js`](frontend/script.js) if your backend is not at `http://localhost:8000`, then serve the `frontend/` folder with a local static server (e.g., VS Code Live Server on `http://127.0.0.1:5500` or Vite on `http://127.0.0.1:5173`, both pre-allowed in CORS):

```bash
cd frontend
python -m http.server 5500
```

---

## API Endpoints

All endpoints except `GET /` require `Authorization: Bearer <firebase_id_token>`.

| Method | Endpoint | Description | Request Body |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Health check | — |
| `POST` | `/process_urls` | Scrape URLs, index in Qdrant, create chat | `{ "urls": ["https://example.com"] }` |
| `POST` | `/chat` | Stream grounded RAG answer (`text/plain`) | `{ "chat_id": "<uuid>", "message": "..." }` |
| `GET` | `/chats` | List all chats for the authenticated user | — |
| `GET` | `/chat/{chat_id}` | Fetch URLs and message history for a chat | — |
| `DELETE` | `/chat/{chat_id}` | Delete chat from Firestore and Qdrant | — |

---

## Author

**K. Aditya Pranihith**  
B.Tech CSE (AI/ML) – VIT-AP

---

## License

MIT License
