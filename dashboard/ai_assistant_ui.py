"""
Streamlit UI component for the RAG-powered AI Vehicle Health Assistant.
Shared cleanly between dashboard/app.py and dashboard/dashboard_filter_update.py.
"""

from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st

from rag_assistant.chatbot import VehicleHealthAssistant


FLEET_SCOPE_LABEL = "Fleet Overview (All Vehicles)"


@st.cache_resource(show_spinner="Initializing AI Vehicle Health Assistant & FAISS knowledge index...")
def get_cached_assistant() -> VehicleHealthAssistant:
    """Create and cache a single VehicleHealthAssistant instance across Streamlit reruns."""
    return VehicleHealthAssistant()


def _init_chat_state() -> None:
    if "ai_chat_messages" not in st.session_state:
        st.session_state["ai_chat_messages"] = []
    if "ai_chat_pending_prompt" not in st.session_state:
        st.session_state["ai_chat_pending_prompt"] = None
    if "ai_chat_report_vid" not in st.session_state:
        st.session_state["ai_chat_report_vid"] = None
    if "ai_chat_report_text" not in st.session_state:
        st.session_state["ai_chat_report_text"] = ""


def _build_suggested_questions(selected_scope: str) -> List[str]:
    if selected_scope and selected_scope != FLEET_SCOPE_LABEL:
        vid = selected_scope
        return [
            f"Explain {vid}'s current health and failure probabilities",
            f"What do {vid}'s sensor readings and alerts indicate?",
            f"What maintenance steps and parts are needed for {vid}?",
            f"Check {vid}'s threshold profile and data quality status",
        ]
    return [
        "Which vehicles are currently critical and why?",
        "Summarize fleet-wide health and hub risk breakdown",
        "What are the top urgent maintenance actions right now?",
        "Explain 12V vs 24V thresholds and any configuration warnings",
    ]


def _render_scope_metrics(df_fleet: pd.DataFrame, selected_scope: str) -> None:
    if df_fleet is None or df_fleet.empty:
        return

    cols = st.columns(4)
    if selected_scope == FLEET_SCOPE_LABEL:
        total_cnt = len(df_fleet)
        crit_cnt = int((df_fleet["status"] == "CRITICAL").sum())
        warn_cnt = int((df_fleet["status"] == "WARNING").sum())
        heal_cnt = int((df_fleet["status"] == "HEALTHY").sum())
        cols[0].metric("Monitored fleet", total_cnt, border=True, height="stretch")
        cols[1].metric("Critical vehicles", crit_cnt, border=True, height="stretch")
        cols[2].metric("Warning vehicles", warn_cnt, border=True, height="stretch")
        cols[3].metric("Healthy vehicles", heal_cnt, border=True, height="stretch")
        return

    match = df_fleet[df_fleet["vehicle_id"].astype(str) == selected_scope]
    if match.empty:
        return
    row = match.iloc[0]
    risk_pct = f"{float(row.get('failure_probability', 0.0) or 0.0) * 100:.1f}%"
    fault_label = str(row.get("predicted_failure_type", "Healthy")).replace("_", " ")
    alerts = row.get("safety_alerts", [])
    alert_cnt = len(alerts) if isinstance(alerts, list) else (0 if not alerts else 1)

    cols[0].metric("Vehicle status", str(row.get("status", "UNKNOWN")), border=True, height="stretch")
    cols[1].metric("Failure probability", risk_pct, border=True, height="stretch")
    cols[2].metric("Predicted fault", fault_label, border=True, height="stretch")
    cols[3].metric("Active safety alerts", alert_cnt, border=True, height="stretch")


def _format_sources_markdown(sources: List[Any], used_vehicle_ids: List[str], scope: str) -> str:
    lines: List[str] = [f"**Telemetry scope:** {scope}"]
    if used_vehicle_ids:
        lines.append(f"**Grounded vehicles:** {', '.join(used_vehicle_ids)}")
    if sources:
        lines.append("**Retrieved maintenance documents (FAISS):**")
        for s in sources:
            page_info = f", page {s.page}" if getattr(s, "page", None) else ""
            lines.append(f"- `{s.source}` ({s.file_type.upper()}{page_info}) — similarity `{s.score:.3f}`")
    else:
        lines.append("No maintenance manual chunks retrieved.")
    return "\n\n".join(lines)


def _handle_suggestion_click(question: str) -> None:
    st.session_state["ai_chat_pending_prompt"] = question


def render_ai_vehicle_assistant(df_fleet: pd.DataFrame, default_vehicle_id: Optional[str] = None) -> None:
    """Render the interactive RAG AI Vehicle Health Assistant section."""
    _init_chat_state()

    st.subheader(":material/smart_toy: AI Vehicle Health Assistant")
    st.caption(
        "Ask about a specific vehicle or fleet-wide health, failure probabilities, sensor readings, "
        "alerts, and maintenance procedures grounded in live telemetry and automotive manuals."
    )

    try:
        assistant = get_cached_assistant()
    except Exception as exc:
        st.error(f"Could not initialize AI Vehicle Health Assistant: {exc}", icon=":material/error:")
        return

    with st.container(border=True):
        # Build vehicle options sorted by risk descending so critical vehicles appear first
        vehicle_labels: Dict[str, str] = {FLEET_SCOPE_LABEL: FLEET_SCOPE_LABEL}
        options = [FLEET_SCOPE_LABEL]
        if df_fleet is not None and not df_fleet.empty:
            ordered = df_fleet.sort_values(by="failure_probability", ascending=False)
            for _, r in ordered.iterrows():
                vid = str(r.get("vehicle_id", ""))
                if not vid:
                    continue
                options.append(vid)
                vehicle_labels[vid] = (
                    f"{vid} · {r.get('brand', '')} {r.get('model', '')} "
                    f"[{r.get('status', 'UNKNOWN')} - {float(r.get('failure_probability', 0.0) or 0.0)*100:.0f}%]"
                )

        if "ai_assistant_scope" not in st.session_state or st.session_state["ai_assistant_scope"] not in options:
            if default_vehicle_id and default_vehicle_id in options:
                st.session_state["ai_assistant_scope"] = default_vehicle_id
            else:
                st.session_state["ai_assistant_scope"] = FLEET_SCOPE_LABEL

        with st.container(horizontal=True, vertical_alignment="bottom"):
            selected_scope = st.selectbox(
                "Telemetry context scope",
                options=options,
                format_func=lambda opt: vehicle_labels.get(opt, opt),
                key="ai_assistant_scope",
            )

            report_target_vid = (
                selected_scope
                if selected_scope != FLEET_SCOPE_LABEL
                else (options[1] if len(options) > 1 else "")
            )
            if st.button(
                "Generate diagnostic report",
                icon=":material/description:",
                key="ai_gen_report_btn",
                disabled=not bool(report_target_vid),
            ):
                report_txt = assistant.generate_diagnostic_report(report_target_vid, df_fleet)
                st.session_state["ai_chat_report_vid"] = report_target_vid
                st.session_state["ai_chat_report_text"] = report_txt

            if st.button(
                "Clear chat",
                icon=":material/delete_sweep:",
                key="ai_clear_chat_btn",
            ):
                st.session_state["ai_chat_messages"] = []
                st.session_state["ai_chat_pending_prompt"] = None
                st.rerun()

        if not assistant.config.groq_api_key:
            st.warning(
                "GROQ_API_KEY is not set. Add it to your `.env` file or environment variables to enable LLM responses.",
                title="Groq API key required",
                icon=":material/key:",
            )

        _render_scope_metrics(df_fleet, selected_scope)

        # Optional diagnostic work order viewer + download triggered from assistant bar
        if st.session_state.get("ai_chat_report_text"):
            rep_vid = st.session_state.get("ai_chat_report_vid", "Vehicle")
            with st.expander(f"Diagnostic work order: {rep_vid}", expanded=True):
                st.text_area(
                    "Diagnostic report preview",
                    value=st.session_state["ai_chat_report_text"],
                    height=240,
                    key="ai_report_preview_area",
                    label_visibility="collapsed",
                )
                with st.container(horizontal=True):
                    st.download_button(
                        label=f"Download {rep_vid} report (.txt)",
                        data=st.session_state["ai_chat_report_text"],
                        file_name=f"Diagnostic_Work_Order_{rep_vid}.txt",
                        mime="text/plain",
                        icon=":material/download:",
                        key="ai_download_report_btn",
                    )
                    if st.button("Close report", key="ai_close_report_btn"):
                        st.session_state["ai_chat_report_text"] = ""
                        st.session_state["ai_chat_report_vid"] = None
                        st.rerun()

        # Suggested quick questions
        suggestions = _build_suggested_questions(selected_scope)
        st.caption("Suggested questions:")
        with st.container(horizontal=True):
            for idx, q_text in enumerate(suggestions):
                st.button(
                    q_text,
                    key=f"ai_suggest_{idx}",
                    on_click=_handle_suggestion_click,
                    args=(q_text,),
                )

        # Scrollable chat history container
        chat_box = st.container(height=420, border=True)
        with chat_box:
            if not st.session_state["ai_chat_messages"]:
                with st.chat_message("assistant", avatar=":material/smart_toy:"):
                    st.markdown(
                        "Hello! I am your **AI Vehicle Health Assistant**. Select a specific vehicle or keep "
                        "**Fleet Overview** active above, then ask about failure risks, sensor anomalies, "
                        "active safety alerts, 12V/24V thresholds, or repair procedures."
                    )
            else:
                for msg in st.session_state["ai_chat_messages"]:
                    avatar = ":material/smart_toy:" if msg["role"] == "assistant" else ":material/person:"
                    with st.chat_message(msg["role"], avatar=avatar):
                        st.markdown(msg["content"])
                        if msg["role"] == "assistant" and (msg.get("sources") or msg.get("scope")):
                            with st.expander("Retrieved maintenance sources & telemetry scope", expanded=False):
                                st.markdown(
                                    _format_sources_markdown(
                                        msg.get("sources", []),
                                        msg.get("used_vehicle_ids", []),
                                        msg.get("scope", "Fleet-Wide"),
                                    )
                                )

        # Inline chat input inside the assistant container
        typed_prompt = st.chat_input(
            "Ask about vehicle health, sensor readings, alerts, or maintenance...",
            key="ai_assistant_chat_input",
            submit_mode="disable",
        )
        pending_prompt = st.session_state.pop("ai_chat_pending_prompt", None)
        active_prompt = typed_prompt or pending_prompt

        if active_prompt:
            history_snapshot = list(st.session_state["ai_chat_messages"])
            st.session_state["ai_chat_messages"].append({"role": "user", "content": active_prompt})

            with chat_box:
                with st.chat_message("user", avatar=":material/person:"):
                    st.markdown(active_prompt)

                with st.chat_message("assistant", avatar=":material/smart_toy:"):
                    with st.status(":shimmer[Retrieving maintenance manuals & live telemetry...]", type="compact") as status:
                        telemetry_ctx, sources, ref_ids, scope = assistant.prepare_context(
                            query=active_prompt,
                            df_fleet=df_fleet,
                            selected_vehicle_id=selected_scope,
                        )
                        status.update(
                            label=f"Grounded in {len(sources)} manual excerpts · Scope: {scope}",
                            state="complete",
                        )

                    meta_out: Dict[str, Any] = {}
                    response_text = st.write_stream(
                        assistant.stream_from_context(
                            query=active_prompt,
                            telemetry_ctx=telemetry_ctx,
                            sources=sources,
                            chat_history=history_snapshot,
                            meta_out=meta_out,
                        )
                    )
                    if not isinstance(response_text, str):
                        response_text = str(response_text)

                    with st.expander("Retrieved maintenance sources & telemetry scope", expanded=False):
                        st.markdown(_format_sources_markdown(sources, ref_ids, scope))

            st.session_state["ai_chat_messages"].append(
                {
                    "role": "assistant",
                    "content": response_text,
                    "sources": sources,
                    "used_vehicle_ids": ref_ids,
                    "scope": scope,
                }
            )

