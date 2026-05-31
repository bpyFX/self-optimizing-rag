import os

import dspy
from dotenv import load_dotenv

load_dotenv()


def configure_dspy(model: str | None = None) -> dspy.LM:
    """Configure DSPy with a local Ollama LM. Returns the LM instance.

    Requires Ollama running locally (ollama serve). Default model: qwen3:14b.
    Override with DSPY_MODEL env var, e.g. DSPY_MODEL=llama3.1:8b
    """
    model = model or os.getenv("DSPY_MODEL", "qwen3:14b")
    lm = dspy.LM(
        f"ollama/{model}",
        max_tokens=1024,
        temperature=0.7,
    )
    dspy.configure(lm=lm)
    return lm


def get_embedding_model() -> str:
    """Embedding model identifier — must be consistent across ingest and retrieve."""
    return os.getenv("EMBEDDING_MODEL", "default")
