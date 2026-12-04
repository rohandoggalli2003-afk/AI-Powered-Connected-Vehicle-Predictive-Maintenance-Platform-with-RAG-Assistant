"""
Configuration loader for the RAG Vehicle Health Assistant.
Reads Groq credentials and RAG settings from .env / environment variables.
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@dataclass(frozen=True)
class RagConfig:
    groq_api_key: str
    groq_model: str
    embedding_model: str
    top_k: int
    knowledge_dir: str
    index_dir: str
    config_dir: str


def get_config(env_path: str | None = None) -> RagConfig:
    """Load environment configuration from .env (without overriding existing OS env vars)."""
    target_env = env_path or os.path.join(PROJECT_ROOT, ".env")
    if os.path.exists(target_env):
        load_dotenv(dotenv_path=target_env, override=False)

    raw_top_k = os.environ.get("RAG_TOP_K", "4").strip()
    try:
        top_k = max(1, min(10, int(raw_top_k)))
    except ValueError:
        top_k = 4

    return RagConfig(
        groq_api_key=os.environ.get("GROQ_API_KEY", "").strip(),
        groq_model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b",
        embedding_model=os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2",
        top_k=top_k,
        knowledge_dir=os.environ.get("RAG_KNOWLEDGE_DIR", os.path.join(PROJECT_ROOT, "knowledge_base")),
        index_dir=os.environ.get("RAG_INDEX_DIR", os.path.join(PROJECT_ROOT, "data", "rag_index")),
        config_dir=os.path.join(PROJECT_ROOT, "config"),
    )
