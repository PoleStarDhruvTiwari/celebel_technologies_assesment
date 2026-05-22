import logging
import sys
import json
import os
import time
import uuid
import re
import io
from datetime import datetime, timezone
from typing import Dict
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# --------------------------- Logging Setup ---------------------------
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "props"):
            log_entry.update(record.props)
        if record.exc_info and record.exc_info[1]:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry)

handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JSONFormatter())
root_logger = logging.getLogger()
root_logger.handlers = []
root_logger.addHandler(handler)
root_logger.setLevel(logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)
logger = logging.getLogger("enterprise_assistant")

# --------------------------- Configuration ---------------------------
def load_config(path="config.yaml"):
    with open(path) as f:
        raw = yaml.safe_load(f)
    for prov, cfg in raw["llm_providers"].items():
        if "api_key" in cfg and isinstance(cfg["api_key"], str):
            if cfg["api_key"].startswith("${") and cfg["api_key"].endswith("}"):
                env_var = cfg["api_key"][2:-1]
                cfg["api_key"] = os.getenv(env_var, "mock-key")
    return raw

config = load_config()
logger.info("Config loaded", extra={"props": {"providers": list(config["llm_providers"].keys())}})

# --------------------------- LLM Clients ---------------------------
class MockLLMClient:
    def __init__(self, model):
        self.model = model

    async def generate(self, messages, tools=None, tool_choice=None):
        logger.info("MockLLM generating", extra={"props": {"model": self.model}})
        class Choice:
            class Message:
                content = f"Mock response from {self.model}."
                tool_calls = None
        class Usage:
            prompt_tokens = 10
            completion_tokens = 5
            total_tokens = 15
        class Response:
            choices = [Choice()]
            usage = Usage()
        return Response()

class OpenAIClient:
    def __init__(self, api_key, base_url, model):
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    async def generate(self, messages, tools=None, tool_choice=None):
        logger.info("OpenAI call", extra={"props": {"model": self.model, "n_msgs": len(messages)}})
        params = {"model": self.model, "messages": messages, "temperature": 0.2}
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice or "auto"
        resp = await self.client.chat.completions.create(**params)
        logger.info("OpenAI response", extra={"props": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens
        }})
        return resp

class AnthropicClient:
    def __init__(self, api_key, model):
        import anthropic
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.model = model

    async def generate(self, messages, tools=None, tool_choice=None):
        logger.info("Anthropic call", extra={"props": {"model": self.model, "n_msgs": len(messages)}})
        system_msg = next((m["content"] for m in messages if m["role"] == "system"), None)
        chat_messages = [m for m in messages if m["role"] != "system"]
        params = {"model": self.model, "messages": chat_messages, "max_tokens": 1024, "temperature": 0.2}
        if system_msg:
            params["system"] = system_msg
        resp = await self.client.messages.create(**params)
        tokens = resp.usage.input_tokens + resp.usage.output_tokens
        logger.info("Anthropic response", extra={"props": {"total_tokens": tokens}})
        return resp

def get_llm_client(provider, model):
    prov_cfg = config["llm_providers"][provider]
    if provider == "mock" or prov_cfg["api_key"] == "mock-key":
        return MockLLMClient(model)
    if provider == "openai":
        return OpenAIClient(prov_cfg["api_key"], prov_cfg.get("base_url", "https://api.openai.com/v1"), model)
    if provider == "anthropic":
        return AnthropicClient(prov_cfg["api_key"], model)
    raise ValueError(f"Unsupported provider: {provider}")

# --------------------------- Session Store ---------------------------
class Session:
    def __init__(self, session_id):
        self.session_id = session_id
        self.messages = []

    def add_message(self, role, content):
        self.messages.append({"role": role, "content": content})

    def get_messages(self, n=20):
        return self.messages[-n:]

sessions: Dict[str, Session] = {}

def get_session(session_id):
    if session_id not in sessions:
        sessions[session_id] = Session(session_id)
        logger.info("New session created", extra={"props": {"session_id": session_id}})
    return sessions[session_id]

# --------------------------- Document Ingestion ---------------------------
async def parse_document(filename, content, content_type):
    ext = Path(filename).suffix.lower()
    if ext == ".txt":
        return content.decode("utf-8", errors="ignore")
    if ext == ".pdf":
        from pypdf import PdfReader
        pdf_file = io.BytesIO(content)
        reader = PdfReader(pdf_file)
        return "\n".join(page.extract_text() for page in reader.pages)
    if ext == ".docx":
        from docx import Document
        doc_file = io.BytesIO(content)
        doc = Document(doc_file)
        return "\n".join(para.text for para in doc.paragraphs)
    raise ValueError(f"Unsupported file type: {ext}")

def chunk_text(text, chunk_size=1000, chunk_overlap=200):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    return splitter.split_text(text)
# --------------------------- Vector Store ---------------------------
vector_store = None
try:
    if config["llm_providers"]["openai"]["api_key"] == "mock-key":
        from langchain_community.embeddings import FakeEmbeddings
        embedding_fn = FakeEmbeddings(size=1536)
    else:
        from langchain_openai import OpenAIEmbeddings
        embedding_fn = OpenAIEmbeddings(
            model=config["document_processing"]["embedding_model"],
            api_key=config["llm_providers"]["openai"]["api_key"]
        )
    from langchain_chroma import Chroma
    vector_store = Chroma(
        collection_name="policy_docs",
        embedding_function=embedding_fn,
        persist_directory="./chroma_db"
    )
    logger.info("Vector store initialized")
except Exception as e:
    logger.error("Failed to init vector store", exc_info=True)

async def add_to_vector_store(texts, metadata=None):
    from langchain.schema import Document
    docs = [Document(page_content=t, metadata=metadata or {}) for t in texts]
    ids = [str(uuid.uuid4()) for _ in docs]
    await vector_store.aadd_documents(documents=docs, ids=ids)
    logger.info(f"Added {len(docs)} chunks to vector store")

async def search_docs(query, k=4):
    if vector_store is None:
        return []
    docs = await vector_store.asimilarity_search(query, k=k)
    logger.info(f"Found {len(docs)} documents for query")
    return docs

# --------------------------- Tools ---------------------------
async def rag_tool(query, session_id):
    logger.info("RAG tool called", extra={"props": {"query": query}})
    docs = await search_docs(query)
    if not docs:
        return "No relevant documents found."
    context = "\n\n".join(
        f"Source: {d.metadata.get('source','unknown')}\n{d.page_content}" for d in docs
    )
    llm = get_llm_client(**config["tool_llm_mapping"]["rag_search"])
    prompt = (
        "Based on the following policy documents, answer the question. "
        "If the answer cannot be found, say so.\n\n"
        f"Documents:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    )
    resp = await llm.generate([{"role": "user", "content": prompt}])
    return resp.choices[0].message.content

async def youtube_qa_tool(url, question, session_id):
    logger.info("YouTube tool called", extra={"props": {"url": url}})
    from youtube_transcript_api import YouTubeTranscriptApi
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11})"
    match = re.search(pattern, url)
    if not match:
        return "Invalid YouTube URL."
    video_id = match.group(1)
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        text = " ".join([item["text"] for item in transcript])
        if len(text) > 8000:
            text = text[:8000] + "..."
    except Exception as e:
        logger.error("Transcript fetch failed", exc_info=True)
        return f"Error fetching transcript: {e}"
    llm = get_llm_client(**config["tool_llm_mapping"]["youtube_qa"])
    prompt = (
        "Based on the following YouTube video transcript, answer the question. "
        "If the answer is not in the transcript, say so.\n\n"
        f"Transcript:\n{text}\n\nQuestion: {question}\n\nAnswer:"
    )
    resp = await llm.generate([{"role": "user", "content": prompt}])
    return resp.choices[0].message.content

async def web_search_tool(query, session_id):
    logger.info("Web search tool called", extra={"props": {"query": query}})
    import httpx
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
                timeout=10.0
            )
            data = resp.json()
            snippets = []
            if data.get("AbstractText"):
                snippets.append(data["AbstractText"])
            for r in data.get("Results", [])[:3]:
                snippets.append(r.get("Text", ""))
            search_text = "\n".join(snippets) if snippets else "No results found."
    except Exception as e:
        logger.error("Web search failed", exc_info=True)
        return f"Web search error: {e}"
    llm = get_llm_client(**config["tool_llm_mapping"]["web_search"])
    prompt = (
        "Using the following web search results, answer the question accurately.\n\n"
        f"Results:\n{search_text}\n\nQuestion: {query}\n\nAnswer:"
    )
    resp = await llm.generate([{"role": "user", "content": prompt}])
    return resp.choices[0].message.content

async def general_chat_tool(message, session_id):
    logger.info("General chat tool called")
    llm = get_llm_client(**config["tool_llm_mapping"]["general_chat"])
    resp = await llm.generate([{"role": "user", "content": message}])
    return resp.choices[0].message.content

# Tool definitions for the router
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "Search internal policy documents",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "youtube_qa",
            "description": "Answer questions about a YouTube video",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "question": {"type": "string"}
                },
                "required": ["url", "question"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "general_chat",
            "description": "Handle general conversation or knowledge questions",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"]
            }
        }
    }
]

# --------------------------- Orchestrator ---------------------------
router_llm = get_llm_client(**config["router"])
final_answer_llm = get_llm_client(**config["tool_llm_mapping"]["final_answer_generator"])

async def handle_message(session_id, message):
    start = time.time()
    logger.info("New message", extra={"props": {"session_id": session_id, "message": message}})
    session = get_session(session_id)
    history = session.get_messages()
    messages = [
        {"role": "system", "content": "You are an Enterprise Policy Assistant. Choose the right tool for the user's question."}
    ] + history + [{"role": "user", "content": message}]

    # Router decides which tool to use
    resp = await router_llm.generate(messages, tools=TOOLS, tool_choice="auto")
    choice = resp.choices[0]
    if choice.message.tool_calls:
        tool_call = choice.message.tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = json.loads(tool_call.function.arguments)
        logger.info(f"Tool selected: {tool_name}", extra={"props": {"args": tool_args}})

        # Execute the chosen tool
        try:
            if tool_name == "rag_search":
                tool_result = await rag_tool(tool_args["query"], session_id)
            elif tool_name == "youtube_qa":
                tool_result = await youtube_qa_tool(tool_args["url"], tool_args["question"], session_id)
            elif tool_name == "web_search":
                tool_result = await web_search_tool(tool_args["query"], session_id)
            elif tool_name == "general_chat":
                tool_result = await general_chat_tool(tool_args["message"], session_id)
            else:
                tool_result = "Unknown tool requested."
        except Exception as e:
            logger.error("Tool execution failed", exc_info=True)
            tool_result = f"Error using {tool_name}: {e}"

        # Append tool result and generate final answer
        messages.append({"role": "assistant", "content": None, "tool_calls": [tool_call]})
        messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": tool_result})
        final_resp = await final_answer_llm.generate(messages)
        answer = final_resp.choices[0].message.content
    else:
        answer = choice.message.content

    # Save conversation
    session.add_message("user", message)
    session.add_message("assistant", answer)
    elapsed = time.time() - start
    logger.info("Response ready", extra={"props": {"session_id": session_id, "duration": elapsed}})
    return {"response": answer, "session_id": session_id}

# --------------------------- FastAPI App ---------------------------
app = FastAPI(title="Enterprise Policy Assistant")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/chat")
async def chat(payload: dict):
    session_id = payload.get("session_id", str(uuid.uuid4()))
    message = payload.get("message")
    if not message:
        raise HTTPException(400, "message required")
    return await handle_message(session_id, message)

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    logger.info(f"Uploading {file.filename}")
    content = await file.read()
    text = await parse_document(file.filename, content, file.content_type)
    chunks = chunk_text(
        text,
        config["document_processing"]["chunk_size"],
        config["document_processing"]["chunk_overlap"]
    )
    await add_to_vector_store(chunks, metadata={"source": file.filename})
    return {"status": "ok", "chunks": len(chunks)}

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)