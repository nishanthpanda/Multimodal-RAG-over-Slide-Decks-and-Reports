"""Provider adapters for text-and-image prompts and embedding models."""

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.config import Settings


class LocalMiniLMEmbeddings(Embeddings):
    """Lightweight ONNX MiniLM-L6-v2 embedder without PyTorch or ChromaDB."""

    _REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self) -> None:
        self._session = None
        self._tokenizer = None
        self._input_names: set[str] = set()

    def _load(self) -> None:
        if self._session is not None:
            return
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_path = hf_hub_download(repo_id=self._REPO_ID, filename="onnx/model.onnx")
        tokenizer_path = hf_hub_download(repo_id=self._REPO_ID, filename="tokenizer.json")
        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.enable_truncation(max_length=256)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self._input_names = {inp.name for inp in session.get_inputs()}
        self._tokenizer = tokenizer
        self._session = session

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._load()
        encoded = self._tokenizer.encode_batch(texts)
        input_ids = np.array([item.ids for item in encoded], dtype=np.int64)
        attention_mask = np.array([item.attention_mask for item in encoded], dtype=np.int64)
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self._input_names:
            inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        token_embeddings = self._session.run(None, inputs)[0]
        mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
        pooled = (token_embeddings * mask).sum(axis=1) / np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), a_min=1e-12, a_max=None)
        return (pooled / norms).astype(np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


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
    # Groq is an inference provider; use local ONNX MiniLM embeddings as fallback.
    return LocalMiniLMEmbeddings()


def image_part(settings: Settings, data_uri: str) -> dict:
    """Return the provider-specific LangChain image-content shape."""
    if settings.ai_provider == "groq":
        return {"type": "image_url", "image_url": {"url": data_uri}}
    return {"type": "image_url", "image_url": data_uri}
