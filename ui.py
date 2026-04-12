from __future__ import annotations

import html
import time
from pathlib import Path
from uuid import uuid4

import streamlit as st


MODE_CONFIG = {
    "Text": {
        "nav_label": "Text assistant",
        "headline": "Grounded text workspace",
        "description": "Ask questions, optionally anchor them to a PDF, and keep answers in a clean chat timeline.",
        "placeholder": "Ask a question, summarize a document, or draft a response...",
        "submit_label": "Generate response",
        "spinner_label": "Generating response...",
        "empty_title": "Start a text conversation",
        "empty_body": "Use the composer below to ask a question. Add a PDF in the sidebar when you want retrieval-augmented answers.",
    },
    "Image": {
        "nav_label": "Image studio",
        "headline": "Visual generation workspace",
        "description": "Turn prompts into images with a faster preview model or a higher-fidelity diffusion model.",
        "placeholder": "Describe the scene, art direction, lighting, lens, mood, and composition...",
        "submit_label": "Generate image",
        "spinner_label": "Rendering image...",
        "empty_title": "Create your first image",
        "empty_body": "Describe what you want to see. Strong prompts usually include subject, style, lighting, and framing.",
    },
    "Audio": {
        "nav_label": "Audio studio",
        "headline": "Speech synthesis workspace",
        "description": "Convert text into natural-sounding speech and keep downloadable outputs alongside your prompt history.",
        "placeholder": "Paste the script you want converted into speech...",
        "submit_label": "Generate audio",
        "spinner_label": "Synthesizing audio...",
        "empty_title": "Create your first audio clip",
        "empty_body": "Paste narration, dialogue, or a short announcement to generate a spoken audio response.",
    },
}

THEMES = {
    "Dark": {
        "bg": "#0f1115",
        "bg_secondary": "#171a21",
        "surface": "rgba(28, 30, 37, 0.82)",
        "surface_strong": "rgba(24, 26, 33, 0.96)",
        "border": "rgba(212, 154, 58, 0.16)",
        "text": "#f6efe5",
        "muted": "#b4a89a",
        "primary": "#d49a3a",
        "secondary": "#211d22",
        "accent": "#4ca79a",
        "success": "#74c58d",
        "danger": "#e07b70",
        "glow_one": "rgba(212, 154, 58, 0.18)",
        "glow_two": "rgba(76, 167, 154, 0.14)",
        "shadow": "0 28px 70px rgba(0, 0, 0, 0.38)",
    },
    "Light": {
        "bg": "#f4efe8",
        "bg_secondary": "#fcfaf6",
        "surface": "rgba(255, 251, 245, 0.92)",
        "surface_strong": "rgba(255, 255, 255, 0.98)",
        "border": "rgba(181, 118, 25, 0.14)",
        "text": "#251d17",
        "muted": "#6d6259",
        "primary": "#b57619",
        "secondary": "#efe0c7",
        "accent": "#1f7f73",
        "success": "#2d7c4d",
        "danger": "#b0493f",
        "glow_one": "rgba(181, 118, 25, 0.14)",
        "glow_two": "rgba(31, 127, 115, 0.12)",
        "shadow": "0 18px 50px rgba(93, 75, 41, 0.09)",
    },
}


def initialize_session_state(default_image_model: str) -> None:
    defaults = {
        "theme": "Dark",
        "current_mode": "Text",
        "conversations": {mode: [] for mode in MODE_CONFIG},
        "rag_retriever": None,
        "text_uploaded_file_name": None,
        "text_uploaded_signature": None,
        "gemini_api_key": "",
        "selected_image_model": default_image_model,
        "audio_api_key": "",
        "prompt_text": "",
        "prompt_image": "",
        "prompt_audio": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_theme(theme_name: str) -> None:
    palette = THEMES.get(theme_name, THEMES["Dark"])
    st.markdown(
        f"""
        <style>
        :root {{
            --bg: {palette["bg"]};
            --bg-secondary: {palette["bg_secondary"]};
            --surface: {palette["surface"]};
            --surface-strong: {palette["surface_strong"]};
            --border: {palette["border"]};
            --text: {palette["text"]};
            --muted: {palette["muted"]};
            --primary: {palette["primary"]};
            --secondary: {palette["secondary"]};
            --accent: {palette["accent"]};
            --success: {palette["success"]};
            --danger: {palette["danger"]};
            --shadow: {palette["shadow"]};
        }}

        @keyframes ambientShift {{
            0% {{ background-position: 0% 0%, 100% 0%, 50% 0%; }}
            50% {{ background-position: 10% 5%, 90% 8%, 50% 100%; }}
            100% {{ background-position: 0% 0%, 100% 0%, 50% 0%; }}
        }}

        @keyframes cardRise {{
            from {{
                opacity: 0;
                transform: translateY(16px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        @keyframes borderGlow {{
            0%, 100% {{ box-shadow: var(--shadow); }}
            50% {{ box-shadow: 0 22px 52px rgba(212, 154, 58, 0.12); }}
        }}

        @keyframes composerFloat {{
            from {{
                opacity: 0;
                transform: translateY(12px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        .stApp {{
            background:
                radial-gradient(circle at top left, {palette["glow_one"]}, transparent 32%),
                radial-gradient(circle at top right, {palette["glow_two"]}, transparent 28%),
                linear-gradient(180deg, var(--bg-secondary) 0%, var(--bg) 100%);
            background-size: 140% 140%, 130% 130%, 100% 100%;
            animation: ambientShift 20s ease-in-out infinite;
            color: var(--text);
            font-family: "Trebuchet MS", "Segoe UI", sans-serif;
        }}

        .main .block-container {{
            max-width: 1440px;
            padding-top: 2rem;
            padding-bottom: 8rem;
        }}

        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, var(--surface-strong) 0%, rgba(7, 17, 31, 0.04) 100%);
            border-right: 1px solid var(--border);
        }}

        [data-testid="stSidebar"] * {{
            color: var(--text);
        }}

        .panel-card,
        .hero-card,
        .empty-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 28px;
            padding: 1.2rem 1.25rem;
            box-shadow: var(--shadow);
            backdrop-filter: blur(18px);
            animation: cardRise 0.5s ease both;
        }}

        .hero-card {{
            padding: 1.65rem;
            margin-bottom: 1rem;
            position: relative;
            overflow: hidden;
            animation: cardRise 0.6s ease both, borderGlow 7s ease-in-out infinite;
        }}

        .hero-card::after {{
            content: "";
            position: absolute;
            inset: -20% auto auto 50%;
            width: 240px;
            height: 240px;
            border-radius: 999px;
            background: radial-gradient(circle, {palette["glow_one"]} 0%, transparent 70%);
            transform: translateX(-50%);
            pointer-events: none;
        }}

        .eyebrow {{
            display: inline-block;
            margin-bottom: 0.85rem;
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            background: rgba(212, 154, 58, 0.12);
            border: 1px solid rgba(212, 154, 58, 0.22);
            color: var(--primary);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}

        .hero-title,
        .panel-title {{
            margin: 0;
            font-family: Georgia, "Segoe UI", serif;
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.2;
            color: var(--text);
        }}

        .panel-title {{
            font-size: 1.05rem;
            margin-bottom: 0.35rem;
        }}

        .hero-copy,
        .caption-text,
        .card-copy {{
            color: var(--muted);
            margin: 0;
            line-height: 1.6;
        }}

        .panel-card ul {{
            margin: 0.7rem 0 0 1rem;
            padding: 0;
            color: var(--text);
        }}

        .panel-card li {{
            margin-bottom: 0.35rem;
        }}

        .status-row {{
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin-top: 1rem;
        }}

        .status-pill,
        .meta-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            border: 1px solid var(--border);
            background: rgba(255, 255, 255, 0.05);
            color: var(--text);
            font-size: 0.78rem;
        }}

        .metric-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--text);
            margin: 0.2rem 0;
        }}

        .metric-label {{
            font-size: 0.82rem;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}

        div[data-testid="stChatMessage"] {{
            animation: cardRise 0.35s ease both;
        }}

        div[data-testid="stChatMessageContent"] {{
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.02) 0%, var(--surface) 100%);
            border: 1px solid var(--border);
            border-radius: 22px;
            padding: 1rem 1.05rem;
            box-shadow: var(--shadow);
        }}

        div[data-testid="stChatMessageContent"] p,
        div[data-testid="stChatMessageContent"] li {{
            color: var(--text);
        }}

        div[data-testid="stTextArea"] textarea,
        div[data-testid="stTextInput"] input,
        div[data-baseweb="select"] > div,
        div[data-testid="stFileUploader"] section {{
            background: var(--surface-strong) !important;
            border: 1px solid var(--border) !important;
            border-radius: 20px !important;
            color: var(--text) !important;
        }}

        div[data-baseweb="base-input"] textarea::placeholder,
        div[data-baseweb="input"] input::placeholder {{
            color: var(--muted) !important;
        }}

        [data-testid="stChatInput"] {{
            position: sticky;
            bottom: 0.85rem;
            z-index: 20;
            padding-top: 1rem;
            background: linear-gradient(180deg, transparent 0%, rgba(15, 17, 21, 0.06) 20%, var(--bg) 80%);
            animation: composerFloat 0.45s ease both;
        }}

        [data-testid="stChatInput"] > div {{
            max-width: 980px;
            margin: 0 auto;
            border: 1px solid rgba(212, 154, 58, 0.18);
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.04) 0%, var(--surface-strong) 100%);
            border-radius: 26px;
            padding: 0.55rem 0.7rem;
            box-shadow: var(--shadow);
            backdrop-filter: blur(18px);
        }}

        [data-testid="stChatInput"] textarea {{
            color: var(--text) !important;
            background: transparent !important;
        }}

        [data-testid="stChatInput"] textarea::placeholder {{
            color: var(--muted) !important;
        }}

        [data-testid="stChatInputSubmitButton"] button {{
            border-radius: 18px !important;
            min-width: 2.8rem;
            min-height: 2.8rem;
            border: 1px solid rgba(212, 154, 58, 0.24) !important;
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent) 100%) !important;
            color: white !important;
        }}

        div[data-testid="stButton"] > button,
        div[data-testid="stDownloadButton"] > button,
        div[data-testid="stFormSubmitButton"] button {{
            width: 100%;
            border-radius: 16px;
            border: 1px solid rgba(212, 154, 58, 0.18);
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent) 100%);
            color: white;
            font-weight: 700;
            padding: 0.68rem 1rem;
            box-shadow: 0 14px 30px rgba(181, 118, 25, 0.16);
        }}

        div[data-testid="stButton"] > button:hover,
        div[data-testid="stDownloadButton"] > button:hover,
        div[data-testid="stFormSubmitButton"] button:hover {{
            border-color: rgba(212, 154, 58, 0.35);
            filter: brightness(1.02);
        }}

        div[data-testid="stVerticalBlock"] div[style*="overflow: auto"] {{
            border: 1px solid var(--border);
            border-radius: 28px;
            padding: 0.85rem 0.7rem 1rem 0.7rem;
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.02) 0%, rgba(255, 255, 255, 0.01) 100%);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.02);
        }}

        div[data-testid="stVerticalBlock"] div[style*="overflow: auto"]::-webkit-scrollbar {{
            width: 10px;
        }}

        div[data-testid="stVerticalBlock"] div[style*="overflow: auto"]::-webkit-scrollbar-thumb {{
            background: linear-gradient(180deg, var(--primary) 0%, var(--accent) 100%);
            border-radius: 999px;
        }}

        .timeline-intro {{
            margin-bottom: 0.8rem;
        }}

        div[data-testid="stRadio"] label,
        div[data-testid="stMarkdownContainer"],
        div[data-testid="stCaptionContainer"] {{
            color: var(--text);
        }}

        .divider-space {{
            height: 0.35rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_message(
    *,
    role: str,
    kind: str,
    content: str = "",
    path: str = "",
    model: str = "",
    latency: float = 0.0,
    meta: dict | None = None,
) -> dict:
    return {
        "id": uuid4().hex,
        "role": role,
        "kind": kind,
        "content": content,
        "path": path,
        "model": model,
        "latency": latency,
        "created_at": time.strftime("%H:%M"),
        "meta": meta or {},
    }


def render_sidebar_brand() -> None:
    st.markdown(
        """
        <div class="panel-card">
            <div class="eyebrow">AI Workspace</div>
            <h1 class="panel-title">Multimodal Studio</h1>
            <p class="card-copy">One interface for grounded text, image generation, and speech output.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(current_mode: str, rag_active: bool) -> None:
    config = MODE_CONFIG[current_mode]
    context_state = "RAG enabled" if rag_active and current_mode == "Text" else "Ready for generation"
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="eyebrow">Multimodal AI Product</div>
            <h1 class="hero-title">{html.escape(config["headline"])}</h1>
            <p class="hero-copy">{html.escape(config["description"])}</p>
            <div class="status-row">
                <span class="status-pill">{html.escape(config["nav_label"])}</span>
                <span class="status-pill">{html.escape(context_state)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(current_mode: str) -> None:
    config = MODE_CONFIG[current_mode]
    st.markdown(
        f"""
        <div class="empty-card">
            <div class="eyebrow">No history yet</div>
            <h2 class="panel-title">{html.escape(config["empty_title"])}</h2>
            <p class="card-copy">{html.escape(config["empty_body"])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_latency(value: float) -> str:
    if not value:
        return "n/a"
    if value < 1:
        return f"{value * 1000:.0f} ms"
    return f"{value:.1f} s"


def _short_model_name(model_name: str) -> str:
    if not model_name:
        return "Unknown model"
    return model_name.split("/")[-1]


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            pills = []
            if message.get("model"):
                pills.append(_short_model_name(message["model"]))
            if message.get("latency"):
                pills.append(format_latency(message["latency"]))
            if message.get("meta", {}).get("rag_used"):
                pills.append("RAG")
            if message.get("meta", {}).get("memory_used"):
                pills.append("Memory")
            pill_markup = "".join(
                f"<span class='meta-pill'>{html.escape(pill)}</span>" for pill in pills
            )
            if pill_markup:
                st.markdown(f"<div class='status-row'>{pill_markup}</div>", unsafe_allow_html=True)

        if message["kind"] == "image" and message.get("path"):
            asset_path = Path(message["path"])
            if asset_path.exists():
                st.image(str(asset_path), use_container_width=True)
                st.caption(
                    f"{message['meta'].get('width', 0)} x {message['meta'].get('height', 0)} px  |  "
                    f"{message['meta'].get('steps', 0)} steps  |  {message['created_at']}"
                )
                with asset_path.open("rb") as file_obj:
                    st.download_button(
                        "Download image",
                        data=file_obj.read(),
                        file_name=asset_path.name,
                        mime="image/png",
                        key=f"download-{message['id']}",
                    )
            else:
                st.error("The generated image file is no longer available.")
        elif message["kind"] == "audio" and message.get("path"):
            asset_path = Path(message["path"])
            if asset_path.exists():
                st.audio(str(asset_path), format="audio/mp3")
                st.caption(f"Voice ready at {message['created_at']}")
                with asset_path.open("rb") as file_obj:
                    st.download_button(
                        "Download audio",
                        data=file_obj.read(),
                        file_name=asset_path.name,
                        mime="audio/mpeg",
                        key=f"download-{message['id']}",
                    )
            else:
                st.error("The generated audio file is no longer available.")
        elif message["kind"] == "error":
            st.error(message["content"])
        else:
            st.markdown(message["content"])


def render_status_panel(
    *,
    current_mode: str,
    history_count: int,
    artifact_count: int,
    active_model: str,
    rag_active: bool,
    gemini_ready: bool,
    audio_ready: bool,
) -> None:
    st.markdown(
        """
        <div class="panel-card">
            <div class="eyebrow">Overview</div>
            <h2 class="panel-title">Workspace status</h2>
            <p class="card-copy">Track active mode, stored history, and modality readiness from one side panel.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_one, col_two = st.columns(2)
    with col_one:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="metric-label">Active mode</div>
                <div class="metric-value">{html.escape(current_mode)}</div>
                <p class="caption-text">{html.escape(active_model)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_two:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="metric-label">History items</div>
                <div class="metric-value">{history_count}</div>
                <p class="caption-text">{artifact_count} downloadable assets</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    readiness = [
        "RAG connected" if rag_active and current_mode == "Text" else "RAG idle",
        "Gemini key ready" if gemini_ready else "Gemini key missing",
        "Audio key ready" if audio_ready else "Audio key missing",
    ]
    readiness_markup = "".join(
        f"<span class='status-pill'>{html.escape(item)}</span>" for item in readiness
    )
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="metric-label">Readiness</div>
            <div class="status-row">{readiness_markup}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
