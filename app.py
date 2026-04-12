from __future__ import annotations

import html
import hashlib
import os
from pathlib import Path

import streamlit as st

from backend import (
    AUDIO_MODEL_NAME,
    DEFAULT_IMAGE_MODEL,
    IMAGE_MODELS,
    TEXT_MODEL_NAME,
    generate_audio,
    generate_image,
    generate_text_response,
    setup_rag_components,
)
from ui import (
    MODE_CONFIG,
    THEMES,
    apply_theme,
    build_message,
    initialize_session_state,
    render_empty_state,
    render_hero,
    render_message,
    render_sidebar_brand,
    render_status_panel,
)

st.set_page_config(page_title="Multimodal AI Studio", layout="wide", page_icon="AI")


@st.cache_resource(show_spinner="Building document index...")
def load_rag_retriever(file_bytes: bytes, file_signature: str):
    return setup_rag_components(file_bytes)


def active_model_label(current_mode: str) -> str:
    if current_mode == "Text":
        return TEXT_MODEL_NAME
    if current_mode == "Image":
        image_model = st.session_state.selected_image_model
        return IMAGE_MODELS[image_model]["label"]
    return AUDIO_MODEL_NAME


def latest_asset_message(history: list[dict]) -> dict | None:
    for message in reversed(history):
        if message["role"] == "assistant" and message["kind"] in {"image", "audio"}:
            return message
    return None


def get_short_term_memory(history: list[dict], limit: int = 6) -> list[dict]:
    memory_items = []
    for message in history:
        if message.get("kind") == "error":
            continue
        if message["role"] not in {"user", "assistant"}:
            continue
        if not str(message.get("content", "")).strip():
            continue
        memory_items.append(
            {
                "role": message["role"],
                "kind": message.get("kind", "text"),
                "content": str(message.get("content", "")).strip(),
            }
        )
    return memory_items[-limit:]


def recent_memory_topics(memory: list[dict], limit: int = 3) -> list[str]:
    topics = [item["content"] for item in memory if item["role"] == "user"]
    return topics[-limit:]


def append_result_to_history(mode: str, result: dict) -> None:
    history = st.session_state.conversations[mode]
    if result["ok"]:
        history.append(
            build_message(
                role="assistant",
                kind=result["kind"],
                content=result.get("content", ""),
                path=result.get("path", ""),
                model=result.get("model", ""),
                latency=result.get("latency", 0.0),
                meta=result.get("meta", {}),
            )
        )
    else:
        history.append(
            build_message(
                role="assistant",
                kind="error",
                content=result.get("error", "Something went wrong."),
                model=result.get("model", ""),
                latency=result.get("latency", 0.0),
                meta=result.get("meta", {}),
            )
        )


initialize_session_state(DEFAULT_IMAGE_MODEL)
apply_theme(st.session_state.theme)

with st.sidebar:
    render_sidebar_brand()
    st.markdown("<div class='divider-space'></div>", unsafe_allow_html=True)

    st.radio(
        "Workspace",
        list(MODE_CONFIG.keys()),
        key="current_mode",
        format_func=lambda mode: MODE_CONFIG[mode]["nav_label"],
    )
    st.radio(
        "Theme",
        list(THEMES.keys()),
        key="theme",
        horizontal=True,
    )

    st.markdown("<div class='divider-space'></div>", unsafe_allow_html=True)
    current_mode = st.session_state.current_mode

    if current_mode == "Text":
        st.subheader("Gemini settings")
        st.text_input(
            "Gemini API key",
            type="password",
            key="gemini_api_key",
            help="Stored only for the current session. You can also set GEMINI_API_KEY in your environment.",
        )
        st.caption("Text chat uses Gemini 2.5 Flash. Basic greetings still work without the key, but full answers need it.")

        st.subheader("Document context")
        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type="pdf",
            key="text_pdf_uploader",
            help="Use your own document to ground text answers.",
        )
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            signature = hashlib.sha1(file_bytes).hexdigest()
            if st.session_state.text_uploaded_signature != signature:
                retriever = load_rag_retriever(file_bytes, signature)
                if retriever:
                    st.session_state.rag_retriever = retriever
                    st.session_state.text_uploaded_signature = signature
                    st.session_state.text_uploaded_file_name = uploaded_file.name
                    chunk_count = getattr(retriever, "chunk_count", 0)
                    page_count = getattr(retriever, "page_count", 0)
                    st.success(
                        f"Indexed {uploaded_file.name} with {chunk_count} chunks across {page_count} pages."
                    )
                else:
                    st.session_state.rag_retriever = None
                    st.session_state.text_uploaded_signature = None
                    st.session_state.text_uploaded_file_name = None
                    st.error("The PDF could not be indexed.")
        elif st.session_state.text_uploaded_signature:
            st.session_state.rag_retriever = None
            st.session_state.text_uploaded_signature = None
            st.session_state.text_uploaded_file_name = None
            st.info("Document context removed.")

        st.info(f"Text model: {TEXT_MODEL_NAME}")
        st.caption("PDF context uses fast local chunking and retrieval, so upload should complete quickly.")

    elif current_mode == "Image":
        st.subheader("Image model")
        st.selectbox(
            "Choose a generation model",
            list(IMAGE_MODELS.keys()),
            key="selected_image_model",
            format_func=lambda model_id: (
                f"{IMAGE_MODELS[model_id]['label']}  |  {IMAGE_MODELS[model_id]['description']}"
            ),
        )
        st.caption("Diffusion models are much faster on GPU. SDXL Turbo is best for low-latency previews.")

    else:
        st.subheader("Audio settings")
        st.text_input(
            "ElevenLabs API key",
            type="password",
            key="audio_api_key",
            help="Stored only for the current session. Use environment variables for deployment.",
        )
        st.caption("Keep API keys in environment variables or secrets when you deploy this app.")

    st.markdown("<div class='divider-space'></div>", unsafe_allow_html=True)
    clear_current, clear_all = st.columns(2)
    with clear_current:
        if st.button("Clear mode"):
            st.session_state.conversations[current_mode] = []
            st.rerun()
    with clear_all:
        if st.button("Clear all"):
            st.session_state.conversations = {mode: [] for mode in MODE_CONFIG}
            st.rerun()

current_mode = st.session_state.current_mode
history = st.session_state.conversations[current_mode]
rag_active = current_mode == "Text" and st.session_state.rag_retriever is not None
gemini_ready = bool(st.session_state.gemini_api_key.strip()) or bool(os.getenv("GEMINI_API_KEY", "")) or bool(os.getenv("GOOGLE_API_KEY", ""))
audio_ready = bool(st.session_state.audio_api_key.strip()) or bool(os.getenv("ELEVENLABS_API_KEY", ""))
artifact_count = sum(1 for item in history if item["kind"] in {"image", "audio"} and item.get("path"))
mode_config = MODE_CONFIG[current_mode]

render_hero(current_mode, rag_active)

main_col, side_col = st.columns([1.65, 0.85], gap="large")

with main_col:
    st.markdown(
        f"""
        <div class="panel-card timeline-intro">
            <div class="eyebrow">Conversation Feed</div>
            <h2 class="panel-title">{html.escape(mode_config["nav_label"])}</h2>
            <p class="card-copy">Your chat stays scrollable above a shared fixed composer, so text, image, and audio all feel like one continuous workspace.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    history_container = st.container(height=680, border=False)
    with history_container:
        if history:
            for item in history:
                render_message(item)
        else:
            render_empty_state(current_mode)

with side_col:
    render_status_panel(
        current_mode=current_mode,
        history_count=len(history),
        artifact_count=artifact_count,
        active_model=active_model_label(current_mode),
        rag_active=rag_active,
        gemini_ready=gemini_ready,
        audio_ready=audio_ready,
    )

    if current_mode == "Text" and st.session_state.text_uploaded_file_name:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="metric-label">Document source</div>
                <div class="metric-value" style="font-size: 1.05rem;">{st.session_state.text_uploaded_file_name}</div>
                <p class="caption-text">Responses can reference retrieved chunks from this file.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if current_mode == "Text":
        memory_topics = recent_memory_topics(get_short_term_memory(history))
        if memory_topics:
            memory_lines = "".join(
                f"<li>{html.escape(topic[:110])}</li>" for topic in memory_topics
            )
            st.markdown(
                f"""
                <div class="panel-card">
                    <div class="metric-label">Short-term memory</div>
                    <div class="metric-value" style="font-size: 1.05rem;">Recent session context</div>
                    <p class="caption-text">The last few text turns are reused to keep follow-up answers coherent.</p>
                    <ul>{memory_lines}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="panel-card">
                    <div class="metric-label">Short-term memory</div>
                    <div class="metric-value" style="font-size: 1.05rem;">Waiting for context</div>
                    <p class="caption-text">Recent text prompts from this session will appear here and be used for follow-up questions.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    latest_asset = latest_asset_message(history)
    if latest_asset and latest_asset.get("path") and Path(latest_asset["path"]).exists():
        st.markdown(
            """
            <div class="panel-card">
                <div class="metric-label">Latest output</div>
                <div class="metric-value" style="font-size: 1.05rem;">Recent artifact</div>
                <p class="caption-text">Preview the most recent downloadable result.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if latest_asset["kind"] == "image":
            st.image(latest_asset["path"], use_container_width=True)
        else:
            st.audio(latest_asset["path"], format="audio/mp3")

    st.markdown(
        """
        <div class="panel-card">
            <div class="metric-label">Experience</div>
            <div class="metric-value" style="font-size: 1.05rem;">Shared bottom composer</div>
            <p class="caption-text">All three modes now use the same fixed bottom prompt field, with the content area scrolling independently above it.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

user_prompt = st.chat_input(mode_config["placeholder"], key="global_chat_prompt")

if user_prompt is not None:
    prompt = user_prompt.strip()
    if not prompt:
        st.warning("Please enter a prompt before submitting.")
    else:
        text_memory = get_short_term_memory(history) if current_mode == "Text" else []
        st.session_state.conversations[current_mode].append(
            build_message(role="user", kind="text", content=prompt)
        )

        with st.spinner(MODE_CONFIG[current_mode]["spinner_label"]):
            if current_mode == "Text":
                result = generate_text_response(
                    prompt,
                    retriever=st.session_state.rag_retriever,
                    memory=text_memory,
                    api_key=st.session_state.gemini_api_key,
                )
            elif current_mode == "Image":
                result = generate_image(prompt, st.session_state.selected_image_model)
            else:
                result = generate_audio(prompt, api_key=st.session_state.audio_api_key)

        append_result_to_history(current_mode, result)
        st.rerun()
