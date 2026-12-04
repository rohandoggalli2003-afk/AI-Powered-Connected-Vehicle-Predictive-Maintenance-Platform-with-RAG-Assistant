"""
Groq-powered RAG Vehicle Health Assistant.
Combines FAISS retrieval over automotive maintenance documents with grounded
real-time fleet telemetry, ML predictions, alerts, and threshold policies.
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional

import pandas as pd
from groq import Groq

from rag_assistant.config import RagConfig, get_config
from rag_assistant.telemetry_context import build_grounded_context, load_threshold_catalog
from rag_assistant.vector_store import FaissVectorStore, RetrievedChunk
from reports.report_generator import MaintenanceReportGenerator

logger = logging.getLogger("rag_assistant.chatbot")

SYSTEM_PROMPT = """You are the AI Vehicle Health Assistant for the Real-Time Connected Vehicle Analytics and Predictive Maintenance System.

STRICT GROUNDING RULES:
1. Base all numerical facts (vehicle IDs, brands/models, sensor values, failure probabilities, subsystem risk scores, alerts, configuration profiles, and hub locations) STRICTLY on the LIVE TELEMETRY CONTEXT below.
2. NEVER invent, guess, or extrapolate telemetry readings, failure probabilities, alerts, or vehicle IDs not present in the context.
3. If a requested sensor reading, vehicle ID, or metric is missing or marked N/A / UNAVAILABLE, state that clearly.
4. For diagnostic causes, engineering thresholds, maintenance actions, replacement parts, and estimated downtime, rely on the RETRIEVED MAINTENANCE KNOWLEDGE (RAG) excerpts and telemetry catalog actions, citing the source document name when helpful.
5. Distinguish clearly between a specific vehicle's telemetry and fleet-wide aggregates.
6. Keep answers clear, structured, concise, and actionable for fleet engineers and maintenance technicians."""


@dataclass
class AssistantResponse:
    answer: str
    sources: List[RetrievedChunk] = field(default_factory=list)
    used_vehicle_ids: List[str] = field(default_factory=list)
    scope: str = "Fleet-Wide"
    model: str = ""
    error: Optional[str] = None
    latency_ms: float = 0.0


def _format_rag_context(chunks: List[RetrievedChunk]) -> str:
    if not chunks:
        return "No matching maintenance manual excerpts were retrieved."
    parts: List[str] = []
    for idx, ch in enumerate(chunks, start=1):
        loc = f"{ch.source} (page {ch.page})" if ch.page else ch.source
        parts.append(f"[Source {idx}: {loc} | relevance={ch.score:.3f}]\n{ch.text}")
    return "\n\n".join(parts)


def _build_messages(
    query: str,
    telemetry_context: str,
    rag_context: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if chat_history:
        # Include recent turns for conversational continuity without overflowing context
        for msg in chat_history[-6:]:
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

    user_payload = (
        f"=== LIVE TELEMETRY CONTEXT ===\n{telemetry_context}\n\n"
        f"=== RETRIEVED MAINTENANCE KNOWLEDGE (RAG) ===\n{rag_context}\n\n"
        f"=== USER QUESTION ===\n{query.strip()}"
    )
    messages.append({"role": "user", "content": user_payload})
    return messages


class VehicleHealthAssistant:
    """Orchestrates FAISS RAG retrieval, live telemetry grounding, and Groq LLM inference."""

    def __init__(
        self,
        config: Optional[RagConfig] = None,
        vector_store: Optional[FaissVectorStore] = None,
        groq_client: Any = None,
    ):
        self.config = config or get_config()
        self.vector_store = vector_store or self._init_vector_store()
        self._groq_client = groq_client
        self._threshold_catalog = load_threshold_catalog(self.config.config_dir)
        self._report_generator = MaintenanceReportGenerator()

    def _init_vector_store(self) -> FaissVectorStore:
        from rag_assistant.vector_store import SentenceTransformerEmbedder

        store = FaissVectorStore(
            embedder=SentenceTransformerEmbedder(model_name=self.config.embedding_model)
        )
        store.load_or_build(
            knowledge_dir=self.config.knowledge_dir,
            index_dir=self.config.index_dir,
        )
        return store

    def _get_client(self):
        if self._groq_client is not None:
            return self._groq_client
        if not self.config.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is not configured. Add GROQ_API_KEY to your .env file or environment variables."
            )
        self._groq_client = Groq(api_key=self.config.groq_api_key, timeout=45.0)
        return self._groq_client

    def prepare_context(
        self,
        query: str,
        df_fleet: pd.DataFrame,
        selected_vehicle_id: Optional[str] = None,
    ) -> tuple[str, List[RetrievedChunk], List[str], str]:
        """Build grounded telemetry context and retrieve relevant maintenance chunks."""
        telemetry_ctx, ref_ids, scope = build_grounded_context(
            query=query,
            df_fleet=df_fleet,
            selected_vehicle_id=selected_vehicle_id,
            catalog=self._threshold_catalog,
        )
        retrieval_query = query.strip()
        if selected_vehicle_id and selected_vehicle_id != "Fleet Overview (All Vehicles)":
            retrieval_query = f"{selected_vehicle_id} {retrieval_query}"
        sources = self.vector_store.search(retrieval_query, top_k=self.config.top_k)
        return telemetry_ctx, sources, ref_ids, scope

    def ask(
        self,
        query: str,
        df_fleet: pd.DataFrame,
        selected_vehicle_id: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> AssistantResponse:
        """Answer a user query using RAG + live telemetry and return structured AssistantResponse."""
        t0 = time.perf_counter()
        if not query or not query.strip():
            return AssistantResponse(
                answer="Please enter a question about a vehicle or the fleet.",
                error="EMPTY_QUERY",
            )

        telemetry_ctx, sources, ref_ids, scope = self.prepare_context(
            query=query,
            df_fleet=df_fleet,
            selected_vehicle_id=selected_vehicle_id,
        )
        rag_ctx = _format_rag_context(sources)
        messages = _build_messages(query, telemetry_ctx, rag_ctx, chat_history=chat_history)

        try:
            client = self._get_client()
            completion = client.chat.completions.create(
                model=self.config.groq_model,
                messages=messages,
                temperature=0.2,
                max_tokens=1600,
            )
            content = completion.choices[0].message.content or ""
            return AssistantResponse(
                answer=content.strip(),
                sources=sources,
                used_vehicle_ids=ref_ids,
                scope=scope,
                model=self.config.groq_model,
                error=None,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except ValueError as cfg_err:
            return AssistantResponse(
                answer=f"⚠️ Configuration Error: {cfg_err}",
                sources=sources,
                used_vehicle_ids=ref_ids,
                scope=scope,
                model=self.config.groq_model,
                error=str(cfg_err),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            logger.error("Groq inference failed: %s", exc, exc_info=True)
            friendly = self._format_api_error(exc)
            return AssistantResponse(
                answer=friendly,
                sources=sources,
                used_vehicle_ids=ref_ids,
                scope=scope,
                model=self.config.groq_model,
                error=str(exc),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    def stream_from_context(
        self,
        query: str,
        telemetry_ctx: str,
        sources: List[RetrievedChunk],
        chat_history: Optional[List[Dict[str, str]]] = None,
        meta_out: Optional[Dict[str, Any]] = None,
    ) -> Generator[str, None, None]:
        """Stream Groq LLM response from pre-retrieved RAG sources and telemetry context."""
        rag_ctx = _format_rag_context(sources)
        messages = _build_messages(query, telemetry_ctx, rag_ctx, chat_history=chat_history)

        try:
            client = self._get_client()
            stream = client.chat.completions.create(
                model=self.config.groq_model,
                messages=messages,
                temperature=0.2,
                max_tokens=1600,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta
        except Exception as exc:
            logger.error("Groq streaming failed: %s", exc, exc_info=True)
            if meta_out is not None:
                meta_out["error"] = str(exc)
            yield self._format_api_error(exc)

    def stream_ask(
        self,
        query: str,
        df_fleet: pd.DataFrame,
        selected_vehicle_id: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
        meta_out: Optional[Dict[str, Any]] = None,
    ) -> Generator[str, None, None]:
        """Yield streamed tokens for Streamlit st.write_stream while populating meta_out."""
        if not query or not query.strip():
            if meta_out is not None:
                meta_out["error"] = "EMPTY_QUERY"
            yield "Please enter a question about a vehicle or the fleet."
            return

        telemetry_ctx, sources, ref_ids, scope = self.prepare_context(
            query=query,
            df_fleet=df_fleet,
            selected_vehicle_id=selected_vehicle_id,
        )
        if meta_out is not None:
            meta_out["sources"] = sources
            meta_out["used_vehicle_ids"] = ref_ids
            meta_out["scope"] = scope
            meta_out["model"] = self.config.groq_model
            meta_out["error"] = None

        yield from self.stream_from_context(
            query=query,
            telemetry_ctx=telemetry_ctx,
            sources=sources,
            chat_history=chat_history,
            meta_out=meta_out,
        )

    def generate_diagnostic_report(self, vehicle_id: str, df_fleet: pd.DataFrame) -> str:
        """Reuse MaintenanceReportGenerator to produce a grounded diagnostic work order."""
        if df_fleet is None or df_fleet.empty:
            return f"No telemetry available to generate a diagnostic report for {vehicle_id}."
        match = df_fleet[df_fleet["vehicle_id"].astype(str).str.upper() == str(vehicle_id).strip().upper()]
        if match.empty:
            return f"Vehicle '{vehicle_id}' was not found in the current fleet telemetry."
        row_dict = match.iloc[0].to_dict()
        return self._report_generator.generate_report(str(row_dict.get("vehicle_id", vehicle_id)), row_dict, row_dict)

    @staticmethod
    def _format_api_error(exc: Exception) -> str:
        msg = str(exc)
        low = msg.lower()
        if "model_not_found" in low or "does not exist" in low or "404" in low:
            return (
                "⚠️ **Groq Model Unavailable**: The configured `GROQ_MODEL` was not found or is "
                "not enabled for your account. Update `GROQ_MODEL` in `.env` (for example `openai/gpt-oss-120b` or `openai/gpt-oss-20b`)."
            )
        if "401" in low or "authentication" in low or "invalid api key" in low or "invalid_api_key" in low:
            return (
                "⚠️ **Groq Authentication Failed**: Please check `GROQ_API_KEY` in your `.env` "
                "file or container environment variables."
            )
        if "rate" in low or "429" in low:
            return "⏳ **Groq Rate Limit Reached**: Please wait a few seconds and try your question again."
        if "connection" in low or "timeout" in low:
            return "🌐 **Network / Timeout Error**: Could not reach Groq API. Check internet connectivity and retry."
        return f"⚠️ **AI Assistant Error**: Could not generate a response ({msg})."
