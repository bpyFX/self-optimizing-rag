from dspy.evaluate import Evaluate

from src.optimizer import load_devset, validate_answer


def evaluate_module(module, testset=None, num_threads: int = 2) -> float:
    """Evaluate a RAG module on a held-out devset (NOT the trainset).

    Returns a percentage score in [0, 100] (DSPy 3.x convention).
    """
    if testset is None:
        testset = load_devset()
    evaluator = Evaluate(
        devset=testset,
        metric=validate_answer,
        num_threads=num_threads,
        display_progress=True,
    )
    return evaluator(module).score


def compare_before_after(baseline, optimized, testset=None) -> dict:
    print("\n=== Evaluation Results ===\n")
    score_before = evaluate_module(baseline, testset)
    print(f"Baseline score:  {score_before:.2f}")
    score_after = evaluate_module(optimized, testset)
    print(f"Optimized score: {score_after:.2f}")
    improvement = score_after - score_before
    print(f"Improvement:     {improvement:+.2f}")
    return {
        "baseline": score_before,
        "optimized": score_after,
        "improvement": improvement,
    }
