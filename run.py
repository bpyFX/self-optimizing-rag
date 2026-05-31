#!/usr/bin/env python3
"""Self-Optimizing RAG with DSPy.

Usage:
    python run.py ingest                    # Load documents into ChromaDB
    python run.py optimize                  # Optimize the RAG pipeline
    python run.py evaluate                  # Compare baseline vs optimized
    python run.py query "your question"     # Ask one question
    python run.py interactive               # Interactive query loop
"""

import sys

import dspy

from src.config import configure_dspy
from src.evaluate import compare_before_after
from src.ingest import create_chroma_db
from src.optimizer import (
    load_optimized,
    load_trainset,
    optimize_rag,
    save_optimized,
)
from src.rag import RAG, ChromadbRetriever


def _setup_dspy() -> None:
    configure_dspy()
    dspy.configure(rm=ChromadbRetriever())


def _load_rag_or_baseline() -> RAG:
    rag = RAG()
    try:
        load_optimized(rag)
        print("(using optimized pipeline)")
    except FileNotFoundError:
        print("(using baseline pipeline)")
    return rag


def cmd_ingest() -> None:
    print("Ingesting documents into ChromaDB...")
    create_chroma_db()
    print("Done.")


def cmd_optimize() -> None:
    _setup_dspy()
    trainset = load_trainset()
    print(f"Loaded {len(trainset)} training examples")
    print("Optimizing RAG pipeline...")
    optimized = optimize_rag(RAG(), trainset)
    save_optimized(optimized)
    print("Optimization complete.")


def cmd_evaluate() -> None:
    _setup_dspy()
    optimized = RAG()
    try:
        load_optimized(optimized)
    except FileNotFoundError:
        print("No optimized module found. Run 'python run.py optimize' first.")
        return
    compare_before_after(RAG(), optimized)


def cmd_query(question: str) -> None:
    _setup_dspy()
    rag = _load_rag_or_baseline()
    result = rag(question=question)
    print(f"\nQuestion: {question}")
    print(f"Answer:   {result.answer}")
    print(f"\nSources:\n{result.context}")


def cmd_interactive() -> None:
    _setup_dspy()
    rag = _load_rag_or_baseline()
    print("\nSelf-Optimizing RAG — Interactive Mode")
    print("Type 'quit' to exit\n")
    try:
        while True:
            question = input("Question: ").strip()
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue
            result = rag(question=question)
            print(f"\nAnswer: {result.answer}")
            print(f"Query used: {result.query}\n")
    except (KeyboardInterrupt, EOFError):
        print("\nbye")


COMMANDS = {
    "ingest": cmd_ingest,
    "optimize": cmd_optimize,
    "evaluate": cmd_evaluate,
    "interactive": cmd_interactive,
}


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    command = sys.argv[1]
    if command == "query":
        question = " ".join(sys.argv[2:]).strip()
        if not question:
            print("Usage: python run.py query 'your question here'")
            return
        cmd_query(question)
        return
    handler = COMMANDS.get(command)
    if handler is None:
        print(f"Unknown command: {command}\n")
        print(__doc__)
        return
    handler()


if __name__ == "__main__":
    main()
