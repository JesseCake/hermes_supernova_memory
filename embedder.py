"""Sentence embeddings: all-MiniLM-L6-v2 on onnxruntime, the model ChromaDB uses by default.

The model ships as Chroma's archive (same bytes, same checksum), so memories embedded by the original
Supernova (ChromaDB) and by this plugin live in the same vector space. It is downloaded once into
``~/.cache/hermes-supernova-memory/``; an archive already in Chroma's own cache is reused instead.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tarfile
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"
DIMS = 384
MAX_TOKENS = 256
ARCHIVE_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
ARCHIVE_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
NEEDED = ("model.onnx", "tokenizer.json")

CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "hermes-supernova-memory"
CHROMA_ARCHIVE = Path.home() / ".cache" / "chroma" / "onnx_models" / MODEL_NAME / "onnx.tar.gz"


def model_dir() -> Path:
    override = os.environ.get("SUPERNOVA_MEMORY_MODEL_DIR")
    return Path(override).expanduser() if override else CACHE_DIR / MODEL_NAME


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _extract(archive: Path, dest: Path) -> None:
    """Copy just the files we need out of the archive (never extract paths from it)."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        for name in NEEDED:
            member = members.get(name)
            if member is None:
                raise RuntimeError(f"{archive} has no {name}")
            src = tar.extractfile(member)
            tmp = dest / f".{name}.part"
            with open(tmp, "wb") as out:
                while block := src.read(1 << 20):
                    out.write(block)
            tmp.replace(dest / name)


def ensure_model() -> Path:
    """Directory holding ``model.onnx`` and ``tokenizer.json``, downloading them if needed."""
    dest = model_dir()
    if all((dest / n).is_file() for n in NEEDED):
        return dest
    if CHROMA_ARCHIVE.is_file() and _sha256(CHROMA_ARCHIVE) == ARCHIVE_SHA256:
        logger.info("supernova-memory: using the embedding model from Chroma's cache (%s)", CHROMA_ARCHIVE)
        _extract(CHROMA_ARCHIVE, dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("supernova-memory: downloading the embedding model (%s, 83 MB)", ARCHIVE_URL)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".tar.gz.part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(ARCHIVE_URL, timeout=60) as resp:
            while block := resp.read(1 << 20):
                out.write(block)
        digest = _sha256(tmp)
        if digest != ARCHIVE_SHA256:
            raise RuntimeError(f"embedding model checksum mismatch ({digest}); not using it")
        _extract(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


class Embedder:
    """Thread-safe and stateless apart from the loaded model; one per process is plenty."""

    def __init__(self, directory: Optional[Path] = None, threads: int = 2):
        self._dir = directory
        self._threads = threads
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime as ort
            from tokenizers import Tokenizer

            directory = self._dir or ensure_model()
            tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
            tok.enable_truncation(MAX_TOKENS)
            tok.enable_padding()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self._threads
            opts.log_severity_level = 3
            self._session = ort.InferenceSession(str(directory / "model.onnx"), opts,
                                                 providers=["CPUExecutionProvider"])
            self._tokenizer = tok

    def embed(self, texts: Sequence[str], batch: int = 32) -> np.ndarray:
        """Unit-length float32 vectors, one row per text (mean pooling, as Chroma does)."""
        if not texts:
            return np.zeros((0, DIMS), np.float32)
        self.load()
        rows = []
        for start in range(0, len(texts), batch):
            enc = self._tokenizer.encode_batch([t or " " for t in texts[start:start + batch]])
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            out = self._session.run(None, {"input_ids": ids, "attention_mask": mask,
                                           "token_type_ids": np.zeros_like(ids)})[0]
            pooled = (out * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)
            rows.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
        return np.concatenate(rows).astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


_shared: Optional[Embedder] = None
_shared_lock = threading.Lock()


def shared_embedder() -> Embedder:
    """The process-wide embedder (the model is the same for every profile, so sharing it is safe)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = Embedder()
        return _shared
