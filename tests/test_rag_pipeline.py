from src.pipeline.rag_pipeline import RAGPipeline
from src.generation.model_router import LLMRouter


class FakeExtractor:
    def extract(self, _pdf_path):
        class Page:
            def __init__(self, text, metadata):
                self.text = text
                self.metadata = metadata

        return [
            Page("first page text", {"source": "a.pdf", "page": 1}),
            Page("second page text", {"source": "a.pdf", "page": 2}),
        ]


class FakeChunker:
    def chunk_documents(self, documents):
        out = []
        for idx, d in enumerate(documents):
            out.append({"text": d["text"], "metadata": {**d["metadata"], "chunk_id": idx}})
        return out


class FakeEmbeddingService:
    dimension = 3

    def embed_documents(self, texts):
        return [[float(i), 0.0, 0.0] for i, _ in enumerate(texts)]

    def embed_query(self, _text):
        return [1.0, 0.0, 0.0]


class FakeVectorDB:
    def __init__(self):
        self.docs = []

    def add_documents(self, embeddings, documents, ids=None):
        self.docs = list(zip(embeddings, documents, ids or []))

    def search(self, query_embedding, top_k=5, filter_dict=None):
        _ = (query_embedding, filter_dict)
        return [
            {"id": "1", "text": "alpha", "metadata": {"page": 1}, "score": 0.1},
            {"id": "2", "text": "beta", "metadata": {"page": 2}, "score": 0.2},
        ][:top_k]

    def delete(self, ids):
        _ = ids


class FakeRouter:
    def get_route(self, route_name):
        class Route:
            model = "fake-model"

        _ = route_name
        return Route()

    def generate(
        self,
        prompt,
        route_name="openai",
        model=None,
        api_key=None,
        temperature=0.2,
        max_tokens=800,
        system_prompt=None,
    ):
        _ = (prompt, route_name, model, api_key, temperature, max_tokens, system_prompt)
        return "final answer"


def test_ingest_pdf_and_query():
    pipeline = RAGPipeline(
        extractor=FakeExtractor(),
        chunker=FakeChunker(),
        embedding_service=FakeEmbeddingService(),
        vector_db=FakeVectorDB(),
    )

    stats = pipeline.ingest_pdf("a.pdf")
    assert stats["status"] == "success"
    assert stats["pages_extracted"] == 2
    assert stats["chunks_created"] == 2

    results = pipeline.query("what is in doc", top_k=1)
    assert len(results) == 1
    assert results[0]["metadata"]["page"] == 1


def test_context_generation():
    pipeline = RAGPipeline(
        extractor=FakeExtractor(),
        chunker=FakeChunker(),
        embedding_service=FakeEmbeddingService(),
        vector_db=FakeVectorDB(),
    )

    context = pipeline.get_context_for_llm("query", top_k=2, max_tokens=100)
    assert "[Document 1]" in context


def test_ask_uses_router():
    pipeline = RAGPipeline(
        extractor=FakeExtractor(),
        chunker=FakeChunker(),
        embedding_service=FakeEmbeddingService(),
        vector_db=FakeVectorDB(),
        llm_router=FakeRouter(),
    )

    result = pipeline.ask("What is this?", route_name="deepseek", top_k=1)
    assert result["answer"] == "final answer"
    assert result["route"] == "deepseek"
    assert result["model"] == "fake-model"
    assert len(result["contexts"]) == 1


def test_default_routes_present():
    router = LLMRouter()
    for route_name in ["openai", "deepseek", "kimi", "qwencoder", "gemini"]:
        assert route_name in router.list_routes()
