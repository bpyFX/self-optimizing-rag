"""End-to-end pipeline test using a stub LM (no real API calls).

Verifies the wiring between config / retriever / RAG module / optimizer /
evaluator / save+load. Does not test answer quality — that requires a real LM.
"""

import itertools
import os
import tempfile

import dspy
from dspy.utils import DummyLM

from src.evaluate import evaluate_module
from src.optimizer import (
    load_devset,
    load_optimized,
    load_trainset,
    optimize_rag,
    save_optimized,
)
from src.rag import RAG, ChromadbRetriever

_QUERY_RESPONSE = {"reasoning": "think about query", "query": "Lumina license"}
_ANSWER_RESPONSE = {"reasoning": "look at context", "answer": "Apache 2.0 license"}


def _make_canned_lm(n_responses: int = 200) -> DummyLM:
    """DummyLM that alternates query-stage and answer-stage responses.

    Each `RAG.forward()` issues two LM calls (ChainOfThought generate_query
    then generate_answer); DummyLM list mode pops one entry per call.
    """
    return DummyLM(list(itertools.islice(itertools.cycle([_QUERY_RESPONSE, _ANSWER_RESPONSE]), n_responses)))


def test_pipeline_runs_end_to_end():
    dspy.configure(lm=_make_canned_lm())
    dspy.configure(rm=ChromadbRetriever())

    pred = RAG()(question="What license is Lumina?")
    assert pred.answer
    assert pred.context
    assert pred.query


def test_optimize_save_load_evaluate():
    dspy.configure(lm=_make_canned_lm(n_responses=500))
    dspy.configure(rm=ChromadbRetriever())

    optimized = optimize_rag(RAG(), load_trainset(), max_bootstrapped_demos=2)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "opt.json")
        save_optimized(optimized, path)
        assert os.path.exists(path)

        reloaded = RAG()
        load_optimized(reloaded, path)
        assert reloaded(question="What license is Lumina?").answer

    score = evaluate_module(optimized, testset=load_devset(), num_threads=1)
    assert isinstance(score, (int, float))
