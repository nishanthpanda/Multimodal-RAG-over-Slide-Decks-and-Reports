"""Provider adapters for text-and-image prompts and embedding models."""

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.embeddings import Embeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.config import Settings


class ChromaDefaultEmbeddings(Embeddings):
    """Small local embedding adapter; avoids the PyTorch/Sentence Transformers stack."""

    def __init__(self) -> None:
        self._embedder = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, vector)) for vector in self._embedder(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(map(float, self._embedder([text])[0]))


def build_chat_model(settings: Settings):
    if settings.ai_provider == "gemini":
        if not settings.google_api_key or settings.google_api_key == "replace-me":
            raise ValueError("Set GOOGLE_API_KEY in .env before using AI_PROVIDER=gemini.")
        return ChatGoogleGenerativeAI(
            model=settings.gemini_chat_model,
            google_api_key=settings.google_api_key,
            max_retries=0, timeout=settings.model_timeout_seconds,
            max_output_tokens=settings.max_output_tokens,
        )

    if not settings.groq_api_key or settings.groq_api_key == "replace-me":
        raise ValueError("Set GROQ_API_KEY in .env before using AI_PROVIDER=groq.")
    from langchain_groq import ChatGroq

    return ChatGroq(model=settings.groq_chat_model, api_key=settings.groq_api_key,
                    max_retries=0, timeout=settings.model_timeout_seconds, max_tokens=settings.max_output_tokens)


def build_embeddings(settings: Settings):
    if settings.ai_provider == "gemini":
        if not settings.google_api_key or settings.google_api_key == "replace-me":
            raise ValueError("Set GOOGLE_API_KEY in .env before using AI_PROVIDER=gemini.")
        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.google_api_key,
        )
    # Groq is an inference provider; Chroma ships a smaller local embedding fallback.
    return ChromaDefaultEmbeddings()


def image_part(settings: Settings, data_uri: str) -> dict:
    """Return the provider-specific LangChain image-content shape."""
    if settings.ai_provider == "groq":
        return {"type": "image_url", "image_url": {"url": data_uri}}
    return {"type": "image_url", "image_url": data_uri}
