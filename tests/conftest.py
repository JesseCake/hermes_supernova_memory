"""Import the plugin as a package (``hermes_supernova_memory``, or whatever the folder is called)."""

from __future__ import annotations

import hashlib
import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
PKG = ROOT.name
HERMES_SRC = Path.home() / ".hermes" / "hermes-agent"


def plugin(module: str):
    return importlib.import_module(f"{PKG}.{module}")


class FakeEmbedder:
    """Bag of words hashed into 384 dimensions: texts sharing words are close, others far apart."""

    loaded = True

    def load(self):
        pass

    def embed(self, texts):
        out = np.zeros((len(texts), 384), np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if len(word) > 2:
                    out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1
            norm = np.linalg.norm(out[i])
            out[i] = out[i] / norm if norm else out[i]
            if not norm:
                out[i, 0] = 1
        return out

    def embed_one(self, text):
        return self.embed([text])[0]


@pytest.fixture
def mem(tmp_path):
    memory = plugin("memory")
    m = memory.HouseholdMemory(tmp_path / "supernova_memory", embedder=FakeEmbedder())
    m.people.upsert("Jesse", profiles=("default",), accounts=("telegram:111",))
    m.people.upsert("Dean", profiles=("supernova---dean",))
    yield m
    m.close()
