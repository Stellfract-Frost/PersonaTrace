"""Environment configuration for optional model integrations.

The merged memory path configures itself through arguments/environment; this
dataclass no longer carries the retired v1 decay/rerank/capacity knobs.
"""
import os
from dataclasses import dataclass
from hashlib import sha256


EPISODE_MODEL_ENV = "PERSONA_EMBEDDING_MODEL"


def episode_index_from_env(sqlite_path: str):
    """Build the opt-in local Chroma index shared by MCP and doctor."""
    model_name = os.environ.get(EPISODE_MODEL_ENV, "").strip()
    if not model_name:
        return None

    from .chroma_index import DEFAULT_COLLECTION, ChromaEpisodeIndex

    model_name = os.path.expanduser(model_name)
    if os.path.isdir(model_name):
        model_name = os.path.normcase(os.path.realpath(model_name))
    model = None

    def encode(texts):
        nonlocal model
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
        return model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    in_memory = sqlite_path == ":memory:"
    database = sqlite_path if in_memory else os.path.normcase(os.path.realpath(sqlite_path))
    configured_path = os.environ.get("PERSONA_CHROMA_PATH", "").strip()
    index_path = ":memory:" if in_memory else os.path.expanduser(configured_path or f"{database}.chroma")
    # Even models with the same dimension can produce incompatible vectors.
    # A shared Chroma directory can also contain several separate SQLite stores.
    fingerprint = sha256(f"{database}\n{model_name}".encode("utf-8")).hexdigest()[:20]
    return ChromaEpisodeIndex(index_path, embed_fn=encode, collection_name=f"{DEFAULT_COLLECTION}_{fingerprint}")


@dataclass
class PersonaConfig:
    """LLM and v1-Chroma-migration configuration."""

    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o"
    embed_dims: int = 384
    data_dir: str = "./persona_data"

    @classmethod
    def from_env(cls) -> "PersonaConfig":
        return cls(
            llm_api_key=os.environ.get("PERSONA_LLM_API_KEY", ""),
            llm_base_url=os.environ.get("PERSONA_LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_model=os.environ.get("PERSONA_LLM_MODEL", "gpt-4o"),
            embed_dims=int(os.environ.get("PERSONA_EMBED_DIMS", "384")),
            data_dir=os.environ.get("PERSONA_DATA_DIR", "./persona_data"),
        )

    @property
    def vector_store_path(self) -> str:
        return os.path.join(self.data_dir, "chroma")
