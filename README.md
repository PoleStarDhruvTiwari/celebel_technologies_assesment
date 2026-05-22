Below is a full, detailed README document that you can place at the root of your project.

---

```markdown
# Enterprise Policy & Compliance Assistant

A production‑ready backend with a Streamlit UI that helps employees navigate internal policies, regulatory documents, and general workplace queries through natural language. The system supports three distinct query patterns — document-grounded Q&A (RAG), YouTube video Q&A, and live web search — while maintaining multi‑turn conversational context.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Features](#features)
4. [Project Structure](#project-structure)
5. [Configuration](#configuration)
   - [Mock Mode](#mock-mode)
   - [Multi‑LLM Mapping](#multi-llm-mapping)
6. [Setup & Running](#setup--running)
   - [Using Docker (Recommended)](#using-docker-recommended)
   - [Running Locally](#running-locally)
7. [API Documentation](#api-documentation)
8. [Usage Guide](#usage-guide)
   - [Chatting with the Assistant](#chatting-with-the-assistant)
   - [Uploading Documents](#uploading-documents)
   - [YouTube Q&A](#youtube-qa)
   - [Web Search](#web-search)
9. [Logging & Debugging](#logging--debugging)
10. [Design Decisions](#design-decisions)
11. [Limitations & Future Improvements](#limitations--future-improvements)
12. [Dependencies](#dependencies)

---

## Overview

This assistant is built for **ACME Industries**’ legal and compliance team. It ingests policy documents (PDF, DOCX, TXT), allows mid‑conversation document uploads, answers questions with citations, and can fetch live web results or extract information from YouTube videos. The entire system is config‑driven, supports multiple LLM providers, and works offline with mock keys.

---

## Architecture

```
┌──────────────┐      HTTP (REST)      ┌─────────────────────────────────┐
│  Streamlit   │ ─────────────────────> │       FastAPI Backend          │
│   (UI)       │                       │                                 │
└──────────────┘                       │  ┌───────────────────────────┐  │
                                       │  │     Orchestrator           │  │
                                       │  │  (router + tool dispatch)  │  │
                                       │  └──────┬────────────────────┘  │
                                       │         │                       │
                                       │  ┌──────▼───────────────────┐   │
                                       │  │  Tool Execution          │   │
                                       │  │  RAG / YouTube / Web /   │   │
                                       │  │  General Chat            │   │
                                       │  └──────┬────────────────────  │
                                       │         │                       │
                                       │  ┌──────▼───────────────────┐   │
                                       │  │  LLM Factory             │   │
                                       │  │  OpenAI / Anthropic /    │   │
                                       │  │  Mock                    │   │
                                       │  └──────────────────────────   │
                                       │                                 │
                                       │  ┌───────────────────────────┐  │
                                       │  │  Memory & Vector Store    │  │
                                       │  │  (in‑memory + ChromaDB)   │  │
                                       │  └───────────────────────────┘  │
                                       └─────────────────────────────────┘
```

- **Router LLM** (configurable) decides which tool to invoke based on the user’s message and conversation history.
- **Tools** each call a **dedicated LLM** (defined in `config.yaml`) for final answer generation.
- **Document ingestion** uses ChromaDB for vector storage; embeddings default to OpenAI `text-embedding-3-small` or fake embeddings in mock mode.
- **Session memory** is stored in‑memory (easily replaceable with Redis).

---

## Features

- **Document-grounded Q&A (RAG):** answers with citations from ingested PDF, DOCX, TXT files.
- **YouTube Q&A:** extracts transcript (using `youtube-transcript-api`) and answers questions about the video.
- **Web search:** fetches live results from DuckDuckGo and synthesises an answer.
- **General conversation:** handles greetings, general knowledge, and follow‑up questions.
- **Mid‑conversation document upload:** new documents are indexed immediately without restart.
- **Multi‑turn conversation:** retains history per session and supports follow‑ups like “What about EU employees?”.
- **Config‑driven LLM mapping:** each capability (RAG, YouTube, Web, General) can use a different provider/model. The router and final answer generator are also configurable.
- **Mock mode:** set API keys to `"mock-key"` to run the entire pipeline without external API calls.
- **Structured JSON logging:** every request, tool call, LLM response, and error is logged for debugging.
- **Resilience:** tool failures are caught and communicated to the user without crashing the conversation.

---

## Project Structure

```
enterprise-policy-assistant/
├── backend.py                 ← All backend logic (single file)
├── config.yaml                ← LLM providers, tool mapping, document settings
├── requirements.txt           ← Python dependencies
├── Dockerfile.backend         ← Docker image for the backend
├── frontend/
│   ├── streamlit_app.py       ← Streamlit UI
│   ├── requirements.txt       ← Frontend dependencies
│   └── Dockerfile.frontend    ← Docker image for the frontend
├── docker-compose.yml         ← Orchestrates both services
└── README.md                  ← This file
```

The entire backend is contained in **one file** (`backend.py`) for simplicity, yet it follows production best practices: clean separation of concerns, config‑driven design, and extensive logging.

---

## Configuration

All settings are in `config.yaml`. Two key sections:

### Mock Mode

To develop or demo without real API keys, set the environment variables `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` to `"mock-key"` (or simply don’t set them; the default fallback is `mock-key`).  
The system will then:
- Use `MockLLMClient` (always returns a canned response).
- Use `FakeEmbeddings` for the vector store (all embeddings are zero‑vectors).

This lets you test the entire routing and tool logic without spending API credits.

### Multi‑LLM Mapping

Each capability can be assigned a different provider and model:

```yaml
tool_llm_mapping:
  rag_search:
    provider: anthropic
    model: claude-3-haiku-20240307
  youtube_qa:
    provider: openai
    model: gpt-4o
  web_search:
    provider: openai
    model: gpt-4o-mini
  general_chat:
    provider: openai
    model: gpt-3.5-turbo
  final_answer_generator:
    provider: openai
    model: gpt-4o
```

The **router** (the LLM that decides which tool to use) is also configurable:

```yaml
router:
  provider: openai
  model: gpt-4o-mini
```

This allows you to optimise for cost, latency, or quality per use case.

---

## Setup & Running

### Using Docker (Recommended)

**Prerequisites:** Docker & Docker Compose installed.

1. Clone / copy this project folder.
2. (Optional) Set real API keys:
   ```bash
   export OPENAI_API_KEY=sk-your-key
   export ANTHROPIC_API_KEY=your-key
   ```
   Otherwise, mock mode is active.
3. Run:
   ```bash
   docker compose up --build
   ```
4. Open the UI at [http://localhost:8501](http://localhost:8501).

The backend API will be at [http://localhost:8000](http://localhost:8000) (Swagger docs at `/docs`).

### Running Locally

**Backend:**
```bash
cd backend   # if you separated files; if using single-file, just run from root
pip install -r requirements.txt
python backend.py
```

**Frontend:**
```bash
cd frontend
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Make sure the backend URL in `streamlit_app.py` points to the correct host (`localhost:8000`).

---

## API Documentation

### `POST /chat`

Send a chat message and receive an assistant response.

**Request body (JSON):**
```json
{
  "session_id": "optional-session-id",
  "message": "Can I share customer data with this vendor?"
}
```

**Response (JSON):**
```json
{
  "response": "According to the Data Handling Policy (section 3.2), customer data may only be shared with approved vendors who have signed a DPA…",
  "session_id": "abc123"
}
```

### `POST /upload`

Upload a document (PDF, DOCX, TXT) for ingestion.

**Request:** `multipart/form-data` with a `file` field.

**Response:**
```json
{
  "status": "ok",
  "chunks": 12
}
```

### `GET /health`

Returns `{"status": "ok"}`.

---

## Usage Guide

### Chatting with the Assistant

1. Open `http://localhost:8501`.
2. Type a question. Examples:
   - “What is our data retention policy for HR records?”
   - “Explain the latest amendment to the DPDP Act.” (triggers web search)
   - “Summarise this compliance training: https://youtu.be/...” (triggers YouTube tool)
   - “Hello, what can you do?” (general chat)
3. The assistant will use the appropriate tool and provide a cited answer (in mock mode, you’ll see a mock response).

### Uploading Documents

Use the sidebar to upload PDF/DOCX/TXT files. Once ingested, you can ask questions about them immediately. The assistant will search through all previously uploaded documents.

### YouTube Q&A

Paste a YouTube URL and ask a question about the video. Example:  
*“https://youtu.be/dQw4w9WgXcQ – what is the speaker’s main point about data privacy?”*

### Web Search

For current or external information not in your document corpus, simply ask a question. The router will automatically detect that a live search is needed. Example:  
*“What did SEBI announce yesterday?”*

---

## Logging & Debugging

Every component logs structured JSON to stdout. Each log entry includes:
- `timestamp`
- `level` (INFO, ERROR, etc.)
- `logger` name (`enterprise_assistant`)
- `message`
- Optional `props` object with contextual details (e.g., session ID, model name, token counts).
- `exception` with full stack trace if an error occurs.

**Examples of logged events:**
- Config loading
- New session creation
- Router LLM call (model, message count)
- Tool selection (tool name, arguments)
- Tool execution (query, retrieved documents count)
- LLM response token usage
- Errors during tool execution
- Final response generation time

This makes it easy to trace the entire lifecycle of a request for debugging or telemetry.

---

## Design Decisions

1. **Single‑file backend** – keeps the codebase minimal while maintaining production patterns. All classes and functions are logically grouped.
2. **Config‑driven LLM mapping** – no hard‑coded models; swapping providers or models is a one‑line config change.
3. **Mock‑first development** – the system works offline with `mock-key` and `FakeEmbeddings`, enabling CI/CD pipelines and local testing without internet.
4. **Tool‑based routing** – uses OpenAI‑style function calling (or anthropic tools) so the LLM decides when to retrieve documents, search the web, or handle a simple chat. This is more flexible than hard‑coded regex patterns.
5. **ChromaDB for vector storage** – lightweight, embedded, and requires no separate server. Easy to swap with Qdrant, Pinecone, etc.
6. **In‑memory session store** – sufficient for demonstration and single‑instance deployments; can be swapped with Redis for production.
7. **Structured logging** – every important action is logged in JSON, making the system observable without additional telemetry libraries.

---

## Limitations & Future Improvements

- **Mock mode** does not return real citations; it just echoes the mock response.
- **YouTube Q&A** only processes the first ~8000 characters of the transcript. For longer videos, a proper chunking + retrieval pipeline should be used.
- **Web search** uses DuckDuckGo’s free API, which may be rate‑limited or less comprehensive than Google/Bing. For production, replace with a paid search API.
- **Session persistence** is in‑memory; restarting the backend loses all conversations. Use Redis or a database for production.
- **Document parsing** is basic; complex PDFs with tables or images may not extract perfectly.
- **Authentication and rate‑limiting** are not implemented (but can be added easily via FastAPI middleware).

---

## Dependencies

### Backend (`requirements.txt`)

| Package              | Purpose                                   |
|----------------------|-------------------------------------------|
| fastapi              | REST API framework                        |
| uvicorn              | ASGI server                               |
| pyyaml               | YAML config parsing                       |
| httpx                | Async HTTP client (web search)            |
| openai               | OpenAI API client                         |
| anthropic            | Anthropic API client                      |
| langchain            | Text splitters, base classes              |
| langchain-community  | Community embeddings (FakeEmbeddings)     |
| langchain-openai     | OpenAI embeddings for LangChain           |
| langchain-chroma     | Chroma vector store wrapper               |
| chromadb             | Vector database                           |
| pypdf                | PDF text extraction                       |
| python-docx          | DOCX text extraction                      |
| youtube-transcript-api | Fetch YouTube video transcripts         |
| python-multipart     | File upload support for FastAPI           |

### Frontend (`frontend/requirements.txt`)

| Package   | Purpose          |
|-----------|------------------|
| streamlit | UI framework     |
| requests  | HTTP client      |

---

## License

This project is provided as part of a technical assessment. You are free to adapt and extend it.

---

**Happy building!** If you encounter any issues, check the structured logs in the Docker output or the terminal where the backend is running. For real API usage, remember to set your API keys as environment variables.
```

This README covers everything: architecture, features, configuration, setup, usage, logging, design decisions, and future improvements. It’s ready for your assessment submission.
