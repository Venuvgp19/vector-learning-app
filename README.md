# Vector Learning App — Interactive Vector DB & RAG Playground

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-FF6600)](https://www.trychroma.com/)

An interactive web application for learning vector databases, embeddings, and RAG (Retrieval Augmented Generation) through hands-on exploration. No external AI APIs required — everything runs locally.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Usage Guide](#usage-guide)
- [API Endpoints](#api-endpoints)
- [Project Structure](#project-structure)
- [Screenshots](#screenshots)
- [Learning Concepts](#learning-concepts)
- [License](#license)

---

## Overview

The **Vector Learning App** is a browser-based playground for understanding how vector databases work under the hood. It features a dark-themed interactive UI with 11 tabs, each teaching a different aspect of vector search and RAG pipelines.

Whether you're learning about embeddings for the first time or building a production RAG system, this app gives you instant visual feedback on how text transforms into vectors and how similarity search operates.

---

## Features

### 11 Interactive Tabs

| Tab | Icon | Description |
|-----|------|-------------|
| **RAG Simulator** | 🤖 | Full RAG pipeline: query → retrieve → build context → synthesize answer |
| **Semantic Search** | 🔍 | Search documents by meaning, not keywords |
| **Add Document** | ➕ | Add custom documents with metadata to the collection |
| **Browse** | 📄 | List and manage all stored documents |
| **Vector View** | 📐 | See the raw 384-dimensional embedding vector for any text |
| **Similarity Compare** | 🔗 | Compare two texts with 4 distance metrics |
| **Filtered Search** | 🎯 | Search with metadata filters (topic, source) |
| **Visualize** | 📊 | 2D/3D scatter plot of document embeddings with canvas rendering |
| **Collections** | 📁 | Switch between multiple vector collections |
| **Import/Export** | 💾 | JSON/CSV import and export of document data |
| **Metrics** | 📏 | Learn what cosine, dot, Euclidean, and Manhattan distances mean |

### Key Capabilities

| Feature | Description |
|---------|-------------|
| **Local Embeddings** | Custom ONNX-based embedding function (MiniLM-L6-v2), no API keys |
| **Fallback Embeddings** | Deterministic hash-based projection if ONNX is unavailable |
| **Multi-Collection** | Create and switch between named ChromaDB collections |
| **Metadata Filtering** | Filter by topic, source, or custom metadata fields |
| **Real-time Visualization** | Canvas-based scatter plot of vectors reduced to 2D |
| **Vector Stats** | See mean, std, min, max, L2 norm for any embedding |
| **CRUD Operations** | Add, delete, reset, and seed sample documents |
| **Import/Export** | JSON and CSV formats for data portability |

---

## Architecture

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   Browser UI        │────│   FastAPI Server    │────│   ChromaDB         │
│   (Vanilla JS)      │     │   (Python)          │     │   (Vector Store)   │
│   - 11 Interactive  │     │   - REST API        │     │   - Embeddings     │
│     Tabs            │     │   - CRUD endpoints  │     │   - Metadata       │
│   - Canvas Viz      │     │   - RAG pipeline    │     │   - Persistence    │
└──────────────────┘     └──────────────────┘     └──────────────────┘
                              │
                              ▼
                         ┌──────────────────┐
                         │   Embedding Model │
                         │   - ONNX Runtime  │
                         │   - all-MiniLM    │
                         │   - Fallback hash │
                         └──────────────────┘
```

### RAG Pipeline Flow
```
User Question → Embed Query → Vector Search (ChromaDB) → Retrieve Top-K Docs
                                                               │
                                                               ▼
                    ┌──────────────────────────────────────────────────┐
                    │   Build Context Window                            │
                    │   (concatenate retrieved docs)                  │
                    └──────────────────────────────────────────────────┘
                                            │
                                            ▼
                    ┌──────────────────────────────────────────────────┐
                    │   Synthesize Answer                               │
                    │   (local rule-based synthesis for demo)          │
                    └──────────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Backend** | FastAPI + Uvicorn |
| **Language** | Python 3.10+ |
| **Vector DB** | ChromaDB |
| **Embeddings** | ONNX Runtime (all-MiniLM-L6-v2) |
| **Frontend** | Vanilla HTML/CSS/JS (Jinja2 templates) |
| **Visualization** | HTML5 Canvas (2D scatter plot) |
| **Data** | NumPy for vector operations |
| **Persistence** | ChromaDB SQLite + local files |

---

## Getting Started

### Prerequisites
- Python 3.10+
- ~200MB free space for ONNX model download (first run)

### Installation

```bash
# Clone the repo
git clone https://github.com/Venuvgp19/vector-learning-app.git
cd vector-learning-app

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate
# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the server
uvicorn main:app --reload --port 8001
# Or use the provided script
start.bat  # Windows
./start.sh  # Linux/Mac
```

Open http://localhost:8001 in your browser.

---

## Usage Guide

### 1. RAG Simulator (🤖)
The default tab. Type any question and watch the full RAG pipeline execute:
- **Step 1:** Your question is converted to an embedding vector
- **Step 2:** ChromaDB finds the most similar documents
- **Step 3:** Retrieved documents form a context window
- **Step 4:** A synthesized answer is generated from the context

Example question: *"What is used for monitoring system health?"*

### 2. Semantic Search (🔍)
Type a query like "animals that fly" and see which documents are closest in vector space — even if they don't contain the exact keywords.

### 3. Add Document (➕)
Add your own text with topic and source metadata. It gets embedded and stored immediately. Use "Seed 12 More Samples" to populate with devops/AI/database topics.

### 4. Browse (📄)
See all documents in the active collection. Delete individual docs or reset the entire collection.

### 5. Vector View (📐)
Enter any text and see its raw 384-dimensional embedding vector, plus statistics (mean, std, min, max, L2 norm).

### 6. Similarity Compare (🔗)
Compare two texts with 4 metrics:
- **Cosine Similarity** — Direction match (-1 to 1)
- **Dot Product** — Raw vector product
- **Euclidean Distance** — Straight-line distance
- **Manhattan Distance** — Grid-path distance

### 7. Filtered Search (🎯)
Search within a specific topic (e.g., only "ai" or "devops" documents).

### 8. Visualize (📊)
Interactive 2D scatter plot showing document embeddings reduced from 384D to 2D. Click points to see document text. Hover for similarity details.

### 9. Collections (📁)
Create multiple named collections (e.g., "tutorials", "personal", "work") and switch between them.

### 10. Import/Export (💾)
- **Export:** Download all documents as JSON or CSV
- **Import:** Upload a JSON file to bulk-add documents

### 11. Metrics (📏)
Educational tab explaining what each distance metric means with visual examples.

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main UI (Jinja2 template) |
| `/api/search` | POST | Semantic search with query and n_results |
| `/api/add` | POST | Add a document with text + metadata |
| `/api/delete/{id}` | DELETE | Remove a document by ID |
| `/api/browse` | GET | List all documents in collection |
| `/api/vector` | POST | Get embedding vector for text |
| `/api/similarity` | POST | Compare two texts (4 metrics) |
| `/api/filter` | POST | Search with metadata filters |
| `/api/visualize` | GET | Get 2D projections for scatter plot |
| `/api/metrics/explain` | GET | Distance metrics explanations |
| `/api/rag` | POST | Full RAG pipeline simulation |
| `/api/export/json` | GET | Export collection as JSON |
| `/api/export/csv` | GET | Export collection as CSV |
| `/api/import/json` | POST | Import documents from JSON |
| `/api/collection/info` | GET | Collection stats |
| `/api/collection/reset` | POST | Clear all documents |
| `/api/collection/seed-more` | POST | Add 12 more sample docs |
| `/api/health` | GET | Health check |

---

## Project Structure

```
vector-learning-app/
│
├── main.py                       # FastAPI app + all API routes
├── embeddings.py                  # Custom ONNX embedding function
├── requirements.txt               # Python dependencies
├── sample_data.json               # 8 default sample documents
├── start.bat                      # Windows startup script
├── start.sh                       # Unix startup script (if present)
│
├── chroma_data/                    # ChromaDB persistent storage
│   └── ...
│
├── models/                         # Downloaded ONNX model files
│   └── all-MiniLM-L6-v2.onnx
│
├── exports/                        # Export directory (auto-created)
│
└── templates/
    └── index.html                  # Single-page app with 11 tabs
```

---

## Screenshots

> _The app features a dark-themed cyberpunk-style UI with purple/cyan accents._

### RAG Simulator
Shows pipeline steps, retrieved documents, built context, and synthesized answer side-by-side.

### Vector Visualization
2D scatter plot with colored clusters by topic. Click points to reveal document text.

### Similarity Compare
Side-by-side text input with 4 metric cards showing numerical results.

---

## Learning Concepts

This app teaches these fundamental concepts:

| Concept | How the App Demonstrates It |
|---------|---------------------------|
| **Embeddings** | Vector View tab shows raw 384-dim vectors |
| **Semantic Search** | Search finds "cat" and "feline" as similar |
| **Vector Distance** | Similarity tab shows 4 metrics with explanations |
| **Metadata Filtering** | Filter tab restricts search by topic/source |
| **Dimensionality Reduction** | Visualize tab shows 384D → 2D projection |
| **RAG Pipeline** | RAG tab shows each step explicitly |
| **Context Window** | RAG tab shows how retrieved docs form context |
| **Collections** | Multiple named vector stores |

---

## Sample Documents (Built-in)

The app ships with documents across 5 topics:

| Topic | Example Document |
|-------|-----------------|
| **Animals** | "The cat sat on the mat and looked at the moon." |
| **AI** | "Machine learning models require large datasets for training." |
| **Programming** | "Python is a versatile programming language used in data science." |
| **Databases** | "Vector databases store embeddings for semantic search and RAG." |
| **DevOps** | "Kubernetes orchestrates container deployments at scale." |

Additional 12 documents available via "Seed More Samples" button.

---

## Customization

### Change Embedding Dimensions
Edit `embeddings.py`:
```python
EMB_DIM = 384  # Change to your model's output size
```

### Add Custom Distance Metrics
Edit the `/api/similarity` route in `main.py` to add new calculations.

### Change Visualization Colors
Edit the CSS in `templates/index.html` under `:root` variables.

---

## Future Enhancements

- [ ] 3D visualization with WebGL
- [ ] Real LLM integration for RAG synthesis (currently rule-based)
- [ ] Bulk document upload (PDF/TXT)
- [ ] Embedding model selector (switch between models)
- [ ] Query history and saved searches
- [ ] Multi-user support with persistent sessions

---

## License

MIT © Venuvgp19

---

> Built for learning. No cloud dependencies. No API keys. Just vectors.
