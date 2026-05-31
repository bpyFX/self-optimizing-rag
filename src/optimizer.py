import json

import dspy
from dspy.teleprompt import BootstrapFewShot

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "about", "that",
    "this", "it", "its", "and", "or", "but", "not", "no", "so", "if",
    "than", "too", "very", "just", "then", "there", "when",
}


def load_examples(path: str) -> list[dspy.Example]:
    """Load examples (train or dev) from a JSON file of {question, answer} pairs."""
    with open(path) as f:
        raw = json.load(f)
    return [
        dspy.Example(question=ex["question"], answer=ex["answer"]).with_inputs("question")
        for ex in raw
    ]


def load_trainset(path: str = "./src/data/trainset.json") -> list[dspy.Example]:
    return load_examples(path)


def load_devset(path: str = "./src/data/devset.json") -> list[dspy.Example]:
    return load_examples(path)


def validate_answer(example, pred, trace=None) -> bool:
    """Token-overlap metric on content words.

    Returns True iff at least 50% of expected content tokens (post stopword
    removal) appear in the predicted answer. Stopword filter prevents
    inflated scores from matches like "the the the".
    """
    expected = set(example.answer.lower().split()) - STOPWORDS
    predicted = set(pred.answer.lower().split()) - STOPWORDS
    if not expected:
        return False
    overlap = len(expected & predicted) / len(expected)
    return overlap >= 0.5


def optimize_rag(rag_module, trainset, max_bootstrapped_demos: int = 4):
    """Compile an optimized RAG using BootstrapFewShot.

    BootstrapFewShot runs the pipeline against trainset, keeps successful
    traces (per validate_answer), and bakes them in as few-shot demos.
    """
    optimizer = BootstrapFewShot(
        metric=validate_answer,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=2,
    )
    return optimizer.compile(rag_module, trainset=trainset)


def save_optimized(module, path: str = "./optimized_rag.json") -> None:
    """Save module state (demos + signatures), not architecture.

    Caller must re-instantiate the same module class before load_optimized.
    Changing RAG.__init__ between save and load yields cryptic errors.
    """
    module.save(path)
    print(f"Saved optimized module to {path}")


def load_optimized(module, path: str = "./optimized_rag.json"):
    module.load(path)
    print(f"Loaded optimized module from {path}")
    return module
