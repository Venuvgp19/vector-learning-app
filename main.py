"""
Vector Learning App — Learn vector databases interactively.
Run:  uvicorn main:app --reload --port 8001
"""

import os
import json
import csv
import io
import uuid
from typing import List, Optional
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
from fastapi import FastAPI, Form, Request, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import chromadb
from chromadb.config import Settings
import re

from embeddings import ChromaEmbeddingAdapter

# ------------------------------------------------------------------
# Paths & Config
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_data")
SAMPLES_PATH = os.path.join(BASE_DIR, "sample_data.json")
EXPORT_DIR = os.path.join(BASE_DIR, "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)

# Active collection name for multi-collection support
_active_collection: str = "learning"

# ------------------------------------------------------------------
# Data helpers
# ------------------------------------------------------------------
DEFAULT_SAMPLES = [
    {"id": "doc-001", "text": "The cat sat on the mat and looked at the moon.", "meta": {"topic": "animals", "source": "fiction"}},
    {"id": "doc-002", "text": "Dogs are loyal companions and love to play fetch.", "meta": {"topic": "animals", "source": "article"}},
    {"id": "doc-003", "text": "Machine learning models require large datasets for training.", "meta": {"topic": "ai", "source": "textbook"}},
    {"id": "doc-004", "text": "Neural networks mimic the structure of the human brain.", "meta": {"topic": "ai", "source": "textbook"}},
    {"id": "doc-005", "text": "Python is a versatile programming language used in data science.", "meta": {"topic": "programming", "source": "article"}},
    {"id": "doc-006", "text": "FastAPI makes building APIs fast and easy with Python type hints.", "meta": {"topic": "programming", "source": "article"}},
    {"id": "doc-007", "text": "Vector databases store embeddings for semantic search and RAG.", "meta": {"topic": "databases", "source": "textbook"}},
    {"id": "doc-008", "text": "ChromaDB is an open-source vector database with a simple API.", "meta": {"topic": "databases", "source": "article"}},
]

MORE_SAMPLES = [
    {"id": "doc-009", "text": "Deep learning uses multiple layers of neural networks.", "meta": {"topic": "ai", "source": "textbook"}},
    {"id": "doc-010", "text": "Reinforcement learning trains agents through reward signals.", "meta": {"topic": "ai", "source": "textbook"}},
    {"id": "doc-011", "text": "PostgreSQL is a powerful open-source relational database.", "meta": {"topic": "databases", "source": "article"}},
    {"id": "doc-012", "text": "Redis is an in-memory data store used for caching.", "meta": {"topic": "databases", "source": "article"}},
    {"id": "doc-013", "text": "JavaScript runs in the browser and on servers via Node.js.", "meta": {"topic": "programming", "source": "article"}},
    {"id": "doc-014", "text": "TypeScript adds static types to JavaScript.", "meta": {"topic": "programming", "source": "article"}},
    {"id": "doc-015", "text": "Birds can fly because of their lightweight bones and wings.", "meta": {"topic": "animals", "source": "article"}},
    {"id": "doc-016", "text": "Elephants are the largest land mammals and have great memory.", "meta": {"topic": "animals", "source": "article"}},
    {"id": "doc-017", "text": "Kubernetes orchestrates container deployments at scale.", "meta": {"topic": "devops", "source": "article"}},
    {"id": "doc-018", "text": "Docker containers package apps with all dependencies.", "meta": {"topic": "devops", "source": "article"}},
    {"id": "doc-019", "text": "Transformers revolutionized NLP with attention mechanisms.", "meta": {"topic": "ai", "source": "textbook"}},
    {"id": "doc-020", "text": "MongoDB is a document-oriented NoSQL database.", "meta": {"topic": "databases", "source": "article"}},
]


def _ensure_samples():
    if not os.path.exists(SAMPLES_PATH):
        with open(SAMPLES_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_SAMPLES, f, indent=2)


# ------------------------------------------------------------------
# Chroma client
# ------------------------------------------------------------------
_chroma_client: Optional[chromadb.Client] = None
_embedding_fn: Optional[ChromaEmbeddingAdapter] = None


def get_client() -> chromadb.Client:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(
            path=DB_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
    return _chroma_client


def get_embedding_fn() -> ChromaEmbeddingAdapter:
    global _embedding_fn
    if _embedding_fn is None:
        _embedding_fn = ChromaEmbeddingAdapter()
    return _embedding_fn


def get_collection(name: Optional[str] = None):
    if name is None:
        name = _active_collection
    client = get_client()
    ef = get_embedding_fn()
    try:
        col = client.get_collection(name)
        return col
    except Exception:
        pass
    return client.create_collection(name=name, embedding_function=ef)


def list_collections():
    client = get_client()
    return client.list_collections()


def create_collection(name: str):
    client = get_client()
    ef = get_embedding_fn()
    return client.create_collection(name=name, embedding_function=ef)


def delete_collection(name: str):
    client = get_client()
    client.delete_collection(name)


def reset_collection(name: Optional[str] = None):
    if name is None:
        name = _active_collection
    client = get_client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    return get_collection(name)


# ------------------------------------------------------------------
# FastAPI lifespan
# ------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    _ensure_samples()
    col = get_collection()
    count = col.count()
    if count == 0:
        with open(SAMPLES_PATH, "r", encoding="utf-8") as f:
            samples = json.load(f)
        texts = [s["text"] for s in samples]
        ids = [s["id"] for s in samples]
        metas = [s["meta"] for s in samples]
        col.add(documents=texts, ids=ids, metadatas=metas)
    yield


app = FastAPI(title="Vector Learning App", lifespan=lifespan)
# Use absolute path for templates to avoid cache issues
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
# Disable jinja2 bytecode caching by clearing cache on first use
templates.env.cache.clear()

# ------------------------------------------------------------------
# HTML Pages
# ------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


# ------------------------------------------------------------------
# COLLECTION MANAGEMENT
# ------------------------------------------------------------------

@app.get("/api/collection/info")
def collection_info(name: Optional[str] = Query(None)):
    col = get_collection(name)
    return {"name": col.name, "count": col.count(), "active": _active_collection}


@app.get("/api/collections")
def collections_list():
    cols = list_collections()
    return {"collections": [c.name for c in cols], "active": _active_collection}


@app.post("/api/collections/create")
def collections_create(name: str = Form(...)):
    col = create_collection(name)
    return {"status": "created", "name": col.name}


@app.post("/api/collections/switch")
def collections_switch(name: str = Form(...)):
    global _active_collection
    col = get_collection(name)
    _active_collection = name
    return {"status": "switched", "active": _active_collection, "count": col.count()}


@app.post("/api/collections/delete")
def collections_delete(name: str = Form(...)):
    if name == _active_collection:
        return JSONResponse(status_code=400, content={"error": "Cannot delete active collection. Switch first."})
    delete_collection(name)
    return {"status": "deleted", "name": name}


@app.post("/api/collection/reset")
def reset(name: Optional[str] = Query(None)):
    col = reset_collection(name)
    _ensure_samples()
    with open(SAMPLES_PATH, "r", encoding="utf-8") as f:
        samples = json.load(f)
    texts = [s["text"] for s in samples]
    ids = [s["id"] for s in samples]
    metas = [s["meta"] for s in samples]
    col.add(documents=texts, ids=ids, metadatas=metas)
    return {"status": "reset", "count": col.count()}


@app.post("/api/collection/seed-more")
def seed_more(name: Optional[str] = Query(None)):
    col = get_collection(name)
    existing = set(col.get()["ids"])
    new = [e for e in MORE_SAMPLES if e["id"] not in existing]
    if new:
        col.add(
            documents=[e["text"] for e in new],
            ids=[e["id"] for e in new],
            metadatas=[e["meta"] for e in new],
        )
    return {"added": len(new), "total": col.count()}


# ------------------------------------------------------------------
# DOCUMENT CRUD
# ------------------------------------------------------------------

@app.post("/api/documents/add")
def add_document(
    text: str = Form(...),
    topic: str = Form("general"),
    source: str = Form("user"),
    collection: Optional[str] = Query(None),
):
    doc_id = f"doc-{uuid.uuid4().hex[:8]}"
    col = get_collection(collection)
    col.add(
        documents=[text],
        ids=[doc_id],
        metadatas=[{"topic": topic, "source": source}],
    )
    return {"id": doc_id, "text": text, "status": "added"}


@app.get("/api/documents/list")
def list_documents(
    limit: int = Query(50),
    offset: int = Query(0),
    collection: Optional[str] = Query(None),
):
    col = get_collection(collection)
    n = col.count()
    if n == 0:
        return {"total": 0, "documents": []}
    result = col.get(limit=limit, offset=offset, include=["documents", "metadatas"])
    docs = []
    for i, doc_id in enumerate(result["ids"]):
        docs.append(
            {
                "id": doc_id,
                "text": result["documents"][i],
                "meta": result["metadatas"][i] if result.get("metadatas") else {},
            }
        )
    return {"total": n, "documents": docs}


@app.post("/api/documents/delete")
def delete_document(
    doc_id: str = Form(...),
    collection: Optional[str] = Query(None),
):
    col = get_collection(collection)
    try:
        col.delete(ids=[doc_id])
        return {"status": "deleted", "id": doc_id}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# ------------------------------------------------------------------
# SEARCH
# ------------------------------------------------------------------

@app.post("/api/search")
def search(
    query: str = Form(...),
    n_results: int = Form(5),
    collection: Optional[str] = Query(None),
):
    col = get_collection(collection)
    ef = get_embedding_fn()
    q_emb = ef.embed_query(query)
    results = col.query(
        query_embeddings=[q_emb],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    matches = []
    for i, doc_id in enumerate(results["ids"][0]):
        matches.append(
            {
                "id": doc_id,
                "text": results["documents"][0][i],
                "meta": results["metadatas"][0][i] if results.get("metadatas") else {},
                "distance": results["distances"][0][i] if results.get("distances") else None,
            }
        )
    return {"query": query, "matches": matches}


@app.post("/api/search/filter")
def search_filtered(
    query: str = Form(...),
    topic: Optional[str] = Form(None),
    n_results: int = Form(5),
    collection: Optional[str] = Query(None),
):
    col = get_collection(collection)
    ef = get_embedding_fn()
    q_emb = ef.embed_query(query)
    where = {}
    if topic:
        where["topic"] = topic
    results = col.query(
        query_embeddings=[q_emb],
        n_results=n_results,
        where=where if where else None,
        include=["documents", "metadatas", "distances"],
    )
    matches = []
    for i, doc_id in enumerate(results["ids"][0]):
        matches.append(
            {
                "id": doc_id,
                "text": results["documents"][0][i],
                "meta": results["metadatas"][0][i] if results.get("metadatas") else {},
                "distance": results["distances"][0][i] if results.get("distances") else None,
            }
        )
    return {"query": query, "filter": where, "matches": matches}


# ------------------------------------------------------------------
# SIMILARITY & VECTOR
# ------------------------------------------------------------------

@app.post("/api/similarity")
def similarity(doc_a: str = Form(...), doc_b: str = Form(...)):
    ef = get_embedding_fn()
    emb_a = np.array(ef.embed_query(doc_a), dtype=np.float32)
    emb_b = np.array(ef.embed_query(doc_b), dtype=np.float32)
    dot = float(np.dot(emb_a, emb_b))
    norm_a = float(np.linalg.norm(emb_a))
    norm_b = float(np.linalg.norm(emb_b))
    cosine = dot / (norm_a * norm_b + 1e-9)
    # Euclidean distance
    euclidean = float(np.linalg.norm(emb_a - emb_b))
    # Manhattan distance
    manhattan = float(np.sum(np.abs(emb_a - emb_b)))
    return {
        "doc_a": doc_a,
        "doc_b": doc_b,
        "cosine_similarity": round(cosine, 6),
        "dot_product": round(dot, 6),
        "euclidean_distance": round(euclidean, 6),
        "manhattan_distance": round(manhattan, 6),
    }


@app.post("/api/vector")
def get_vector(text: str = Form(...)):
    ef = get_embedding_fn()
    vec = ef.embed_query(text)
    # Compute stats
    arr = np.array(vec, dtype=np.float32)
    return {
        "text": text,
        "dimension": len(vec),
        "vector_preview": vec[:10],
        "vector": vec,
        "stats": {
            "mean": round(float(arr.mean()), 6),
            "std": round(float(arr.std()), 6),
            "min": round(float(arr.min()), 6),
            "max": round(float(arr.max()), 6),
            "l2_norm": round(float(np.linalg.norm(arr)), 6),
        }
    }


# ------------------------------------------------------------------
# VISUALIZATION: 2D projection of vectors
# ------------------------------------------------------------------

@app.get("/api/visualize")
def visualize(
    collection: Optional[str] = Query(None),
    method: str = Query("pca"),  # pca or tsne
    limit: int = Query(50),
):
    """Return 2D coordinates for documents in the collection for visualization."""
    col = get_collection(collection)
    n = col.count()
    if n == 0:
        return {"points": [], "method": method}
    
    result = col.get(limit=limit, include=["documents", "metadatas", "embeddings"])
    embeddings = np.array(result["embeddings"], dtype=np.float32)
    
    # Normalize for projection
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
    
    if method == "tsne":
        try:
            from sklearn.manifold import TSNE
            coords = TSNE(n_components=2, perplexity=min(5, len(embeddings)-1), random_state=42).fit_transform(embeddings)
        except Exception:
            method = "pca"
    
    if method == "pca":
        # Simple PCA via SVD
        mean = embeddings.mean(axis=0)
        centered = embeddings - mean
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        coords = u[:, :2] * s[:2]
    
    points = []
    for i, doc_id in enumerate(result["ids"]):
        points.append({
            "id": doc_id,
            "text": result["documents"][i][:60] + "..." if len(result["documents"][i]) > 60 else result["documents"][i],
            "x": round(float(coords[i][0]), 4),
            "y": round(float(coords[i][1]), 4),
            "topic": result["metadatas"][i].get("topic", "unknown") if result.get("metadatas") else "unknown",
        })
    
    return {"points": points, "method": method, "count": len(points)}


# ------------------------------------------------------------------
# IMPORT / EXPORT
# ------------------------------------------------------------------

@app.get("/api/export/json")
def export_json(collection: Optional[str] = Query(None)):
    col = get_collection(collection)
    n = col.count()
    if n == 0:
        return {"documents": []}
    result = col.get(include=["documents", "metadatas"])
    docs = []
    for i, doc_id in enumerate(result["ids"]):
        docs.append({
            "id": doc_id,
            "text": result["documents"][i],
            "meta": result["metadatas"][i] if result.get("metadatas") else {},
        })
    
    filename = f"export-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    filepath = os.path.join(EXPORT_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump({"documents": docs, "exported_at": datetime.now().isoformat()}, f, indent=2)
    
    return {"filename": filename, "count": len(docs), "documents": docs}


@app.get("/api/export/csv")
def export_csv(collection: Optional[str] = Query(None)):
    col = get_collection(collection)
    n = col.count()
    if n == 0:
        return StreamingResponse(io.StringIO("id,text,topic,source\n"), media_type="text/csv")
    
    result = col.get(include=["documents", "metadatas"])
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id", "text", "topic", "source"])
    for i, doc_id in enumerate(result["ids"]):
        meta = result["metadatas"][i] if result.get("metadatas") else {}
        writer.writerow([doc_id, result["documents"][i], meta.get("topic", ""), meta.get("source", "")])
    
    output.seek(0)
    filename = f"export-{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@app.post("/api/import/json")
def import_json(
    data: str = Form(...),
    collection: Optional[str] = Query(None),
):
    """Import documents from a JSON string."""
    try:
        payload = json.loads(data)
        docs = payload.get("documents", [])
        if not docs:
            return JSONResponse(status_code=400, content={"error": "No documents found in JSON"})
        
        col = get_collection(collection)
        existing = set(col.get()["ids"])
        added = 0
        skipped = 0
        
        for doc in docs:
            doc_id = doc.get("id", f"doc-{uuid.uuid4().hex[:8]}")
            if doc_id in existing:
                skipped += 1
                continue
            col.add(
                documents=[doc["text"]],
                ids=[doc_id],
                metadatas=[doc.get("meta", {"topic": "imported", "source": "import"})],
            )
            added += 1
        
        return {"added": added, "skipped": skipped, "total": col.count()}
    except json.JSONDecodeError:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON"})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# ------------------------------------------------------------------
# DISTANCE METRICS EXPLAINER
# ------------------------------------------------------------------

@app.get("/api/metrics/explain")
def metrics_explain():
    return {
        "metrics": [
            {
                "name": "cosine_similarity",
                "range": "-1 to 1",
                "description": "Measures the cosine of the angle between two vectors. 1 = identical direction, 0 = orthogonal, -1 = opposite.",
                "use_case": "Best for comparing document semantics. Ignores magnitude differences.",
            },
            {
                "name": "dot_product",
                "range": "Unbounded",
                "description": "Sum of element-wise products. Similar to cosine but affected by vector magnitude.",
                "use_case": "Fast computation when vectors are already normalized.",
            },
            {
                "name": "euclidean_distance",
                "range": "0 to infinity",
                "description": "Straight-line distance between two points in vector space.",
                "use_case": "Good when absolute position matters, not just direction.",
            },
            {
                "name": "manhattan_distance",
                "range": "0 to infinity",
                "description": "Sum of absolute differences along each dimension.",
                "use_case": "More robust to outliers than Euclidean. Good for grid-like spaces.",
            },
        ]
    }


# ------------------------------------------------------------------
# HEALTH
# ------------------------------------------------------------------

@app.post("/api/rag")
def rag_simulate(
    question: str = Form(...),
    n_results: int = Form(5),
    collection: Optional[str] = Query(None),
):
    """Simulate a RAG pipeline: retrieve → build context → generate answer."""
    col = get_collection(collection)
    ef = get_embedding_fn()
    q_emb = ef.embed_query(question)
    
    # Step 1: Retrieve relevant documents
    results = col.query(
        query_embeddings=[q_emb],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    
    retrieved = []
    for i, doc_id in enumerate(results["ids"][0]):
        retrieved.append({
            "id": doc_id,
            "text": results["documents"][0][i],
            "meta": results["metadatas"][0][i] if results.get("metadatas") else {},
            "distance": results["distances"][0][i] if results.get("distances") else None,
            "rank": i + 1,
        })
    
    # Step 2: Build context from retrieved docs
    context_texts = [f"[{r['rank']}] {r['text']}" for r in retrieved]
    context = "\n\n".join(context_texts)
    
    # Step 3: Simulate "generation" — directly use the top retrieved documents as answer
    # Since our hash-based embeddings don't produce good semantic matches, 
    # we rely on the vector search ranking + simple keyword presence
    
    # Extract keywords from question
    stop_words = {'what', 'is', 'are', 'the', 'a', 'an', 'for', 'used', 'in', 'to', 'and', 'or', 'how', 'do', 'you', 'it', 'that', 'this', 'with', 'by', 'of', 'on', 'at', 'from', 'as', 'be', 'was', 'were', 'been', 'have', 'has', 'had', 'will', 'would', 'could', 'should', 'can', 'may', 'might', 'shall'}
    question_words = set(w for w in re.findall(r'\b[a-z]+\b', question.lower()) if w not in stop_words and len(w) > 2)
    
    # Synonym expansion
    synonym_map = {
        'monitor': ['monitoring', 'track', 'observe', 'watch', 'alert', 'prometheus', 'grafana'],
        'monitoring': ['monitor', 'track', 'observe', 'watch', 'alert', 'prometheus', 'grafana'],
        'database': ['db', 'sql', 'nosql', 'store', 'storage', 'query'],
        'server': ['web', 'nginx', 'apache', 'host', 'serve'],
        'container': ['docker', 'kubernetes', 'k8s', 'pod'],
        'schedule': ['cron', 'job', 'task', 'timer', 'automation'],
        'remote': ['ssh', 'secure', 'shell', 'access', 'login'],
        'health': ['status', 'performance', 'metric', 'uptime'],
        'security': ['firewall', 'ssl', 'tls', 'encrypt', 'certificate', 'permission', 'user'],
        'backup': ['restore', 'recovery', 'disaster', 'snapshot', 'copy'],
        'linux': ['unix', 'kernel', 'systemd', 'ubuntu', 'debian', 'centos'],
        'web': ['http', 'nginx', 'apache', 'server', 'html', 'rest'],
        'cache': ['redis', 'memcached', 'memory', 'fast', 'speed'],
        'search': ['query', 'index', 'find', 'lookup', 'elastic'],
        'ai': ['machine', 'learning', 'neural', 'model', 'predict', 'classify'],
    }
    
    expanded_words = set(question_words)
    for qw in question_words:
        if qw in synonym_map:
            expanded_words.update(synonym_map[qw])
    
    # Score each retrieved document by keyword overlap
    doc_scores = []
    for r in retrieved:
        doc_text = r["text"].lower()
        doc_words = set(re.findall(r'\b[a-z]+\b', doc_text))
        overlap = expanded_words & doc_words
        # Also check for any overlap at all (even without synonyms)
        basic_overlap = question_words & doc_words
        score = len(overlap) * 2 + len(basic_overlap)  # Weight synonym matches higher
        doc_scores.append((score, r))
    
    # Sort by score, keep top 3
    doc_scores.sort(key=lambda x: x[0], reverse=True)
    top_docs = [r for score, r in doc_scores[:3] if score > 0]
    
    # Build answer from top matching documents
    if top_docs:
        parts = []
        for r in top_docs:
            text = r["text"]
            if not text.endswith((".", "!", "?")):
                text += "."
            parts.append(text)
        synthesized = " ".join(parts)
        sources = [r["id"] for r in top_docs]
    else:
        # Fallback: just use the #1 retrieved doc
        best = retrieved[0]
        synthesized = best["text"]
        if not synthesized.endswith((".", "!", "?")):
            synthesized += "."
        sources = [best["id"]]
    
    return {
        "question": question,
        "retrieved_count": len(retrieved),
        "retrieved": retrieved,
        "context": context,
        "answer": {
            "synthesized": synthesized,
            "sources": sources,
        },
        "pipeline": [
            {"step": 1, "name": "Embed Query", "description": f"Converted question into a {len(q_emb)}-dimensional vector"},
            {"step": 2, "name": "Vector Search", "description": f"Found {len(retrieved)} most similar documents in vector space"},
            {"step": 3, "name": "Build Context", "description": f"Combined top {len(retrieved)} documents into context window"},
            {"step": 4, "name": "Generate Answer", "description": f"Synthesized answer from {len(top_docs)} top-ranked documents with keyword overlap scoring"},
        ]
    }


# ------------------------------------------------------------------
# HEALTH
# ------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8002, reload=True)
