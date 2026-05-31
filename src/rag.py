import chromadb
import dspy
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


class ChromadbRetriever:
    """Chroma-backed retriever compatible with `dspy.settings.rm`.

    Returns one `Prediction(long_text=...)` per hit — the shape `dspy.Retrieve`
    expects in DSPy 3.x.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        persist_dir: str = "./chroma_db",
        k: int = 3,
    ):
        self.k = k
        client = chromadb.PersistentClient(path=persist_dir)
        self.collection = client.get_collection(
            name=collection_name,
            embedding_function=DefaultEmbeddingFunction(),
        )

    def __call__(self, query: str, k: int | None = None) -> list[dspy.Prediction]:
        result = self.collection.query(query_texts=[query], n_results=k or self.k)
        documents = result["documents"][0] if result["documents"] else []
        return [dspy.Prediction(long_text=doc) for doc in documents]


class GenerateSearchQuery(dspy.Signature):
    """Write a search query to retrieve relevant passages for the question."""

    context = dspy.InputField(desc="previous search context (if any)")
    question = dspy.InputField()
    query = dspy.OutputField(desc="search query for retrieval")


class RAG(dspy.Module):
    """Self-optimizing RAG: generate query → retrieve → generate answer.

    Calls `dspy.settings.rm` directly instead of wrapping it in `dspy.Retrieve`
    because dspy 3.2's `Retrieve.dump_state` rejects the `json_mode` kwarg that
    `BaseModule.save()` passes (upstream bug).
    """

    def __init__(self, num_passages: int = 3):
        super().__init__()
        self.num_passages = num_passages
        self.generate_query = dspy.ChainOfThought(GenerateSearchQuery)
        self.generate_answer = dspy.ChainOfThought("context, question -> answer")

    def forward(self, question: str) -> dspy.Prediction:
        query = self.generate_query(context="", question=question).query
        rm = dspy.settings.rm
        if rm is None:
            raise RuntimeError("No retriever configured; call dspy.configure(rm=...) first.")
        passages = [r.long_text for r in rm(query, k=self.num_passages)]
        context = "\n\n".join(passages)
        answer = self.generate_answer(context=context, question=question)
        return dspy.Prediction(answer=answer.answer, context=context, query=query)
