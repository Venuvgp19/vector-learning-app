"""Simple embeddings using a tiny ONNX model via ort — no torch/transformers required."""
import os
import json
import hashlib
import numpy as np
import httpx
from typing import List

# We will use a small ONNX sentence-transformer via the `chromadb` built-in
# or a tiny embedding function. If onnxruntime is not available, we'll fall
# back to a simple tf-idf + random projection approach for learning purposes.

EMB_DIM = 384
ONNX_MODEL = "all-MiniLM-L6-v2.onnx"
ONNX_URL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx"
TOKENIZER_URL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json"

class SimpleEmbeddingFunction:
    """Embedding function compatible with ChromaDB.
    Falls back to a simple deterministic projection if ONNX is unavailable.
    """

    def __init__(self):
        self._onnx = None
        self._tokenizer = None
        self._fallback = False
        try:
            import onnxruntime as ort
            self._onnx = ort
            self._load_model()
        except Exception:
            self._fallback = True

    def _model_dir(self):
        d = os.path.join(os.path.dirname(__file__), "models")
        os.makedirs(d, exist_ok=True)
        return d

    def _load_model(self):
        import json as _json
        mdir = self._model_dir()
        model_path = os.path.join(mdir, ONNX_MODEL)
        tok_path = os.path.join(mdir, "tokenizer.json")
        if not os.path.exists(model_path):
            self._download(ONNX_URL, model_path)
        if not os.path.exists(tok_path):
            self._download(TOKENIZER_URL, tok_path)
        with open(tok_path, "r", encoding="utf-8") as f:
            self._tokenizer = _json.load(f)
        self._session = self._onnx.InferenceSession(model_path)

    def _download(self, url: str, path: str):
        with httpx.Client(follow_redirects=True, timeout=120) as client:
            r = client.get(url)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)

    def _tokenize(self, text: str, max_length: int = 256):
        """Very basic word-piece-ish tokenization using the HF tokenizer.json vocab."""
        vocab = self._tokenizer.get("model", {}).get("vocab", {})
        unk = vocab.get("[UNK]", 1)
        cls = vocab.get("[CLS]", 2)
        sep = vocab.get("[SEP]", 3)
        tokens = [cls]
        for word in text.lower().split():
            # Simple match or subword splitting — for learning purposes
            # we keep it simple and deterministic.
            w = word.strip(".,!?;:'\"-")
            if w in vocab:
                tokens.append(vocab[w])
            else:
                tokens.append(unk)
            if len(tokens) >= max_length - 1:
                break
        tokens.append(sep)
        attn = [1] * len(tokens)
        # pad
        while len(tokens) < max_length:
            tokens.append(0)
            attn.append(0)
        return tokens[:max_length], attn[:max_length]

    def __call__(self, texts: List[str]) -> List[List[float]]:
        if self._fallback:
            return [self._fallback_embed(t) for t in texts]
        results = []
        for text in texts:
            input_ids, attention_mask = self._tokenize(text)
            inp = {
                "input_ids": np.array([input_ids], dtype=np.int64),
                "attention_mask": np.array([attention_mask], dtype=np.int64),
            }
            # Some ONNX exports also need token_type_ids
            try:
                out = self._session.run(None, inp)
            except Exception:
                # Fallback if model export mismatches
                return [self._fallback_embed(t) for t in texts]
            # Mean pooling over valid tokens
            emb = out[0][0]  # (seq_len, dim)
            mask = np.array(attention_mask)[: emb.shape[0]]
            mask_exp = np.expand_dims(mask, axis=1)
            summed = np.sum(emb * mask_exp, axis=0)
            mean_pooled = summed / (np.sum(mask) + 1e-9)
            norm = np.linalg.norm(mean_pooled)
            if norm > 0:
                mean_pooled = mean_pooled / norm
            results.append(mean_pooled.astype(np.float32).tolist())
        return results

    def _fallback_embed(self, text: str) -> List[float]:
        """Deterministic fallback: hash-based projection.
        Good enough for learning vector search concepts.
        """
        h = hashlib.sha256(text.encode()).digest()
        rng = np.random.default_rng(np.frombuffer(h, dtype=np.uint32)[0])
        vec = rng.standard_normal(EMB_DIM).astype(np.float32)
        # Add some semantic signal: word n-gram hash mixing
        words = text.lower().split()
        for i, w in enumerate(words[:50]):
            wh = hashlib.sha256(w.encode()).digest()
            wseed = np.frombuffer(wh, dtype=np.uint32)[0] + i
            wrng = np.random.default_rng(wseed)
            wvec = wrng.standard_normal(EMB_DIM).astype(np.float32)
            vec += wvec * (1.0 / (i + 1))
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        return self(documents)

    def embed_query(self, query: str) -> List[float]:
        return self([query])[0]


class ChromaEmbeddingAdapter:
    """Wraps our custom embeddings for ChromaDB compatibility."""
    def __init__(self):
        self.ef = SimpleEmbeddingFunction()

    def __call__(self, input: List[str]) -> List[List[float]]:
        return self.ef(input)

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        return self.ef(documents)

    def embed_query(self, query: str) -> List[float]:
        return self.ef([query])[0]

    # ChromaDB internal methods
    def name(self) -> str:
        return "vector-learning-embeddings"

    def dict(self):
        return {"name": self.name()}

    @staticmethod
    def build_from_config(config):
        return ChromaEmbeddingAdapter()

    def get_config(self):
        return {"name": self.name()}
