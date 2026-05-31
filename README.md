# Self-Optimizing RAG with DSPy

## Goal
Build a RAG pipeline that **automatically improves its own prompts** using DSPy's optimizers. No manual prompt engineering — the system learns what works from training data.

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Question   │────▶│  DSPy RAG    │────▶│   Answer    │
└─────────────┘     │  Pipeline    │     └─────────────┘
                    │              │
                    │ 1. Generate  │
                    │    query     │
                    │ 2. Retrieve  │
                    │    from      │◄──── ChromaDB
                    │    ChromaDB  │       (vector store)
                    │ 3. Generate  │
                    │    answer    │◄──── Ollama qwen3:14b (local)
                    └──────────────┘
                           │
                    ┌──────▼──────┐
                    │  Bootstrap  │
                    │  FewShot    │──── Optimizes prompts
                    │  Optimizer  │     using training data
                    └─────────────┘
```

## Project Structure

```
self-optimizing-rag/
├── README.md
├── requirements.txt
├── .env.example
├── src/
│   ├── __init__.py
│   ├── config.py          # DSPy LM + retriever configuration
│   ├── ingest.py          # Document loading, chunking, embedding into ChromaDB
│   ├── rag.py             # DSPy RAG module definition
│   ├── optimizer.py       # Optimization logic (BootstrapFewShot / MIPRO)
│   ├── evaluate.py        # Before/after evaluation
│   └── data/
│       ├── corpus/        # Sample documents to ingest (start with a few .txt or .md files)
│       ├── trainset.json  # Training examples for optimization (70%)
│       └── devset.json     # Held-out eval examples, never seen by optimizer (30%)
├── run.py                 # Main entrypoint: ingest → optimize → evaluate → interactive query
└── tests/
    └── test_rag.py
```

## Step-by-Step Implementation

### Step 1: Setup & Dependencies

**requirements.txt:**
```
dspy>=2.5.0
chromadb>=0.5.0
python-dotenv>=1.0.0
```

**.env.example:**
```
# No API key needed for local Ollama!
# Default model: qwen3:14b (requires: ollama pull qwen3:14b)
# DSPY_MODEL=qwen3:14b
# Embedding model for retrieval (must be same for ingest and retrieve)
# EMBEDDING_MODEL=default
```

> **Cost estimate**: Running locally on Ollama = $0.00 (free).
> BootstrapFewShot with 4 demos on 20 training examples = ~40-80 LM calls.
> On an RTX 4090 with qwen3:14b, expect ~2-5 seconds per call → 2-7 minutes total.
> CPU-only: ~15-30 seconds per call → 10-40 minutes total.

**Install:**
```bash
pip install -r requirements.txt
```

### Step 2: Configuration (`src/config.py`)

```python
import dspy
import os
from dotenv import load_dotenv

load_dotenv()

def configure_dspy(model: str = None):
    """Configure DSPy with a local Ollama LM."""
    model = model or os.getenv("DSPY_MODEL", "qwen3:14b")
    
    lm = dspy.LM(
        f"ollama/{model}",
        max_tokens=1024,
        temperature=0.7,
    )
    dspy.configure(lm=lm)
    return lm


def get_embedding_model():
    """Return the embedding model name. Must be consistent across ingest and retrieve."""
    return os.getenv("EMBEDDING_MODEL", "default")
```

### Step 3: Document Ingestion (`src/ingest.py`)

Load documents, chunk them, and store in ChromaDB.

```python
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from pathlib import Path

def create_chroma_db(
    collection_name: str = "documents",
    persist_dir: str = "./chroma_db",
    corpus_dir: str = "./src/data/corpus",
):
    """Load documents from corpus_dir into ChromaDB."""
    client = chromadb.PersistentClient(path=persist_dir)
    
    # Delete and recreate for clean start
    try:
        client.delete_collection(collection_name)
    except ValueError:
        pass
    
    # Use Chroma's default embedding function (all-MiniLM-L6-v2, runs locally)
    # This same function must be passed to ChromadbRM at retrieval time
    ef = DefaultEmbeddingFunction()
    
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef,
    )
    
    docs_dir = Path(corpus_dir)
    documents = []
    metadatas = []
    ids = []
    
    for file_path in docs_dir.glob("*"):
        if file_path.suffix in (".txt", ".md"):
            text = file_path.read_text(encoding="utf-8")
            
            # Simple chunking: split by paragraphs, ~500 chars each
            chunks = chunk_text(text, max_chars=500, overlap=100)
            
            for j, chunk in enumerate(chunks):
                doc_id = f"{file_path.stem}_chunk_{j}"
                documents.append(chunk)
                metadatas.append({"source": str(file_path), "chunk": j})
                ids.append(doc_id)
    
    if documents:
        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
        )
    
    print(f"Ingested {len(documents)} chunks from {len(list(docs_dir.glob('*')))} files")
    return collection


def chunk_text(text: str, max_chars: int = 500, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks by paragraph boundaries."""
    paragraphs = text.split("\n\n")
    chunks = []
    current = ""
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        
        if len(current) + len(para) > max_chars and current:
            chunks.append(current.strip())
            # Keep overlap from end of previous chunk
            current = current[-overlap:] + "\n\n" + para
        else:
            current += "\n\n" + para if current else para
    
    if current.strip():
        chunks.append(current.strip())
    
    return chunks if chunks else [text.strip()]
```

### Step 4: DSPy RAG Module (`src/rag.py`)

```python
import dspy
from dspy.retrieve.chromadb_rm import ChromadbRM

def get_retriever(collection_name="documents", persist_dir="./chroma_db", k=3):
    """Create a DSPy ChromaDB retriever.

    Uses Chroma's default embedding function (all-MiniLM-L6-v2) — same as ingestion.
    Mismatched embeddings = silent retrieval failure.
    """
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    
    return ChromadbRM(
        collection_name=collection_name,
        persist_directory=persist_dir,
        k=k,
        embedding_function=DefaultEmbeddingFunction(),
    )


class GenerateSearchQuery(dspy.Signature):
    """Write a search query to retrieve relevant passages for the question."""
    context = dspy.InputField(desc="previous search context (if any)")
    question = dspy.InputField()
    query = dspy.OutputField(desc="search query for retrieval")


class RAG(dspy.Module):
    """
    Self-optimizing RAG pipeline.
    
    Three stages:
    1. Generate a search query from the question
    2. Retrieve context from ChromaDB
    3. Generate answer with retrieved context
    """
    
    def __init__(self, num_passages=3):
        super().__init__()
        self.retrieve = dspy.Retrieve(k=num_passages)
        self.generate_query = dspy.ChainOfThought(GenerateSearchQuery)
        self.generate_answer = dspy.ChainOfThought("context, question -> answer")
    
    def forward(self, question):
        # Stage 1: Generate optimized search query
        query = self.generate_query(context="", question=question).query
        
        # Stage 2: Retrieve relevant passages
        passages = self.retrieve(query).passages
        context = "\n\n".join(passages)
        
        # Stage 3: Generate answer with retrieved context
        answer = self.generate_answer(context=context, question=question)
        
        return dspy.Prediction(
            answer=answer.answer,
            context=context,
            query=query,
        )
```

### Step 5: Training Data (`src/data/trainset.json`)

Create a small but representative training set. **The quality of this data is what drives optimization.**

```json
[
    {
        "question": "What is the main topic of the documentation?",
        "answer": "<expected answer based on your corpus>"
    },
    {
        "question": "How does <feature X> work?",
        "answer": "<expected answer based on your corpus>"
    },
    {
        "question": "What are the steps to configure <thing>?",
        "answer": "<expected answer based on your corpus>"
    }
]
```

**Minimum**: 5-10 question/answer pairs. **Ideal**: 20-50 for meaningful optimization.

Split into train/dev/test:
- `trainset.json` — used by the optimizer (70%)
- `devset.json` — used for evaluation only, never seen by optimizer (30%)
- This prevents measuring memorization instead of generalization

### Step 6: Optimizer (`src/optimizer.py`)

```python
import json
import dspy
from dspy.teleprompt import BootstrapFewShot
from src.rag import RAG


def load_trainset(path: str = "./src/data/trainset.json"):
    """Load training examples from JSON."""
    with open(path) as f:
        raw = json.load(f)
    
    return [
        dspy.Example(question=ex["question"], answer=ex["answer"]).with_inputs("question")
        for ex in raw
    ]


# Common stopwords to filter out of metrics (inflates scores otherwise)
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "about", "that",
    "this", "it", "its", "and", "or", "but", "not", "no", "so", "if",
    "than", "too", "very", "just", "than", "then", "there", "when",
}


def validate_answer(example, pred, trace=None):
    """
    Metric for optimization. Returns True if the predicted answer
    contains key content words from the expected answer.
    
    Filters stopwords to avoid inflated scores from matches like "the the the".
    
    Customize further:
    - Exact match: example.answer.lower() == pred.answer.lower()
    - F1 overlap: token-level F1
    - LLM-as-judge: use another LLM call to evaluate (best quality)
    """
    expected_tokens = set(example.answer.lower().split()) - STOPWORDS
    predicted_tokens = set(pred.answer.lower().split()) - STOPWORDS
    
    if not expected_tokens:
        return False
    
    # At least 50% of expected content words should appear in prediction
    overlap = len(expected_tokens & predicted_tokens) / len(expected_tokens)
    return overlap >= 0.5


def optimize_rag(rag_module, trainset, max_bootstrapped_demos=4):
    """
    Optimize the RAG pipeline using BootstrapFewShot.
    
    This will:
    1. Run the pipeline on training examples
    2. Find successful traces (correct answers)
    3. Bootstrap those as few-shot demonstrations
    4. Compile an optimized version with better prompts
    """
    optimizer = BootstrapFewShot(
        metric=validate_answer,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=2,
    )
    
    optimized_rag = optimizer.compile(rag_module, trainset=trainset)
    return optimized_rag


def save_optimized(module, path: str = "./optimized_rag.json"):
    """Save optimized module state.

    NOTE: This saves state (demos, signatures), NOT architecture.
    You must re-instantiate RAG() before loading. If you change RAG.__init__
    after saving, loading old state will produce cryptic errors.
    """
    module.save(path)
    print(f"Saved optimized module to {path}")


def load_optimized(module, path: str = "./optimized_rag.json"):
    """Load optimized module state."""
    module.load(path)
    print(f"Loaded optimized module from {path}")
    return module
```

### Step 7: Evaluation (`src/evaluate.py`)

```python
import dspy
from dspy.evaluate import Evaluate
from src.optimizer import validate_answer, load_trainset


def evaluate_module(module, testset=None, num_threads=4):
    """Evaluate a RAG module on a test set (use devset, NOT trainset)."""
    if testset is None:
        testset = load_trainset("./src/data/devset.json")
    
    evaluator = Evaluate(
        devset=testset,
        metric=validate_answer,
        num_threads=num_threads,
        display_progress=True,
    )
    
    score = evaluator(module)
    return score


def compare_before_after(baseline, optimized, testset=None):
    """Run both modules and compare scores."""
    print("\n=== Evaluation Results ===\n")
    
    score_before = evaluate_module(baseline, testset)
    print(f"Baseline score: {score_before:.2%}")
    
    score_after = evaluate_module(optimized, testset)
    print(f"Optimized score: {score_after:.2%}")
    
    improvement = score_after - score_before
    print(f"Improvement:    {improvement:+.2%}")
    
    return {"baseline": score_before, "optimized": score_after, "improvement": improvement}
```

### Step 8: Main Entrypoint (`run.py`)

```python
#!/usr/bin/env python3
"""
Self-Optimizing RAG with DSPy

Usage:
    python run.py ingest          # Load documents into ChromaDB
    python run.py optimize        # Optimize the RAG pipeline
    python run.py evaluate        # Compare baseline vs optimized
    python run.py query "question" # Ask a question (uses optimized if available)
    python run.py interactive     # Interactive query loop
"""

import sys
import dspy
from src.config import configure_dspy
from src.ingest import create_chroma_db
from src.rag import RAG, get_retriever
from src.optimizer import optimize_rag, save_optimized, load_optimized, load_trainset
from src.evaluate import compare_before_after


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    
    command = sys.argv[1]
    
    if command == "ingest":
        print("Ingesting documents into ChromaDB...")
        create_chroma_db()
        print("Done!")
    
    elif command == "optimize":
        configure_dspy()
        
        # Set up retriever
        retriever = get_retriever()
        dspy.configure(rm=retriever)
        
        # Build baseline RAG
        baseline = RAG()
        
        # Load training data
        trainset = load_trainset()
        print(f"Loaded {len(trainset)} training examples")
        
        # Optimize
        print("Optimizing RAG pipeline...")
        optimized = optimize_rag(baseline, trainset)
        
        # Save
        save_optimized(optimized)
        print("Optimization complete!")
    
    elif command == "evaluate":
        configure_dspy()
        retriever = get_retriever()
        dspy.configure(rm=retriever)
        
        baseline = RAG()
        optimized = RAG()
        try:
            load_optimized(optimized)
        except FileNotFoundError:
            print("No optimized module found. Run 'python run.py optimize' first.")
            return
        
        compare_before_after(baseline, optimized)
    
    elif command == "query":
        question = " ".join(sys.argv[2:])
        if not question:
            print("Usage: python run.py query 'your question here'")
            return
        
        configure_dspy()
        retriever = get_retriever()
        dspy.configure(rm=retriever)
        
        # Try optimized first, fall back to baseline
        rag = RAG()
        try:
            load_optimized(rag)
            print("(using optimized pipeline)")
        except FileNotFoundError:
            print("(using baseline pipeline)")
        
        result = rag(question=question)
        print(f"\nQuestion: {question}")
        print(f"Answer:   {result.answer}")
        print(f"\nSources:\n{result.context}")
    
    elif command == "interactive":
        configure_dspy()
        retriever = get_retriever()
        dspy.configure(rm=retriever)
        
        rag = RAG()
        try:
            load_optimized(rag)
            print("(using optimized pipeline)")
        except FileNotFoundError:
            print("(using baseline pipeline)")
        
        print("\nSelf-Optimizing RAG — Interactive Mode")
        print("Type 'quit' to exit\n")
        
        while True:
            question = input("Question: ").strip()
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue
            
            result = rag(question=question)
            print(f"\nAnswer: {result.answer}")
            print(f"Query used: {result.query}")
            print()
    
    else:
        print(f"Unknown command: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()
```

### Step 9: Sample Corpus (`src/data/corpus/`)

Create 3-5 sample text files with real content to RAG over. Examples:
- A README or documentation file
- A technical blog post
- Product/company information
- FAQ content

**The more domain-specific your corpus, the more interesting the optimization results.**

### Step 10: Tests (`tests/test_rag.py`)

```python
import pytest
import dspy
from src.rag import RAG, GenerateSearchQuery

def test_signature_has_correct_fields():
    sig = GenerateSearchQuery
    assert "question" in sig.input_fields
    assert "query" in sig.output_fields

def test_chunk_text():
    from src.ingest import chunk_text
    text = "A" * 500 + "\n\n" + "B" * 500
    chunks = chunk_text(text, max_chars=500, overlap=100)
    assert len(chunks) >= 2
    # Each chunk should be reasonable size (may slightly exceed max_chars due to overlap)
    assert all(len(c) <= 700 for c in chunks)

def test_trainset_loads():
    from src.optimizer import load_trainset
    trainset = load_trainset()
    assert len(trainset) > 0
    assert all(hasattr(ex, "question") for ex in trainset)
```

## Execution Order

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create sample corpus files in src/data/corpus/
#    (add .txt or .md files with content to RAG over)

# 3. Create training data in src/data/trainset.json
#    (question/answer pairs based on your corpus)

# 4. Start Ollama and pull model
ollama serve &           # start server (or it auto-starts)
ollama pull qwen3:14b    # download model (~9GB)

# 5. Ingest documents
python run.py ingest

# 6. Optimize (this is where the magic happens)
python run.py optimize

# 7. Compare baseline vs optimized
python run.py evaluate

# 8. Query!
python run.py query "your question here"
python run.py interactive
```

## Key Design Decisions

1. **BootstrapFewShot as optimizer**: Best starting point. It finds successful traces and uses them as few-shot examples. Upgrade to MIPRO for more aggressive optimization.

2. **Cosine similarity in ChromaDB**: Good default for semantic search. HNSW index for speed.

3. **Embedding consistency**: Both ingestion and retrieval use Chroma's `DefaultEmbeddingFunction` (all-MiniLM-L6-v2). This runs locally on CPU, costs nothing, and avoids the #1 silent RAG failure: mismatched embedding spaces.

3. **Simple chunking**: Paragraph-based with overlap. Upgrade to semantic chunking (e.g., using embeddings) for better results on longer documents.

4. **Local LLM via Ollama**: qwen3:14b runs on a single RTX 4090 with ~9GB VRAM. No API keys, no cost, full privacy. DSPy connects to Ollama at http://localhost:11434 by default. Override with `DSPY_MODEL` env var.

5. **Substring containment metric**: Simple starting metric. Replace with LLM-as-judge for production quality:
   ```python
   class JudgeAnswer(dspy.Signature):
       """Is the predicted answer correct given the expected answer?"""
       question = dspy.InputField()
       expected = dspy.InputField()
       predicted = dspy.InputField()
       correct: bool = dspy.OutputField()
   ```

## Potential Extensions

- [ ] Add **MIPRO optimizer** for more aggressive prompt tuning
- [ ] Implement **multi-hop RAG** (query → retrieve → generate new query → retrieve again)
- [ ] Add **reranking stage** after retrieval
- [ ] Switch to **semantic chunking** using embeddings
- [ ] Add **LLM-as-judge** evaluation metric
- [ ] Support **PDF/HTML ingestion** (not just .txt/.md)
- [ ] Add **streaming output** for interactive mode
- [ ] Deploy as a **FastAPI service** with a simple web UI
