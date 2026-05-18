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
        "bg": "#09090b",
        "bg_secondary": "#18181b",
        "surface": "rgba(24, 24, 27, 0.65)",
        "surface_strong": "rgba(39, 39, 42, 0.9)",
        "border": "rgba(255, 255, 255, 0.08)",
        "text": "#fafafa",
        "muted": "#a1a1aa",
        "primary": "#818cf8",
        "secondary": "#27272a",
        "accent": "#a78bfa",
        "success": "#10b981",
        "danger": "#ef4444",
        "glow_one": "rgba(129, 140, 248, 0.15)",
        "glow_two": "rgba(167, 139, 250, 0.15)",
        "shadow": "0 8px 32px rgba(0, 0, 0, 0.4)",
    },
    "Light": {
        "bg": "#f8fafc",
        "bg_secondary": "#ffffff",
        "surface": "rgba(255, 255, 255, 0.75)",
        "surface_strong": "rgba(255, 255, 255, 0.95)",
        "border": "rgba(0, 0, 0, 0.06)",
        "text": "#0f172a",
        "muted": "#64748b",
        "primary": "#4f46e5",
        "secondary": "#f1f5f9",
        "accent": "#7c3aed",
        "success": "#10b981",
        "danger": "#ef4444",
        "glow_one": "rgba(79, 70, 229, 0.08)",
        "glow_two": "rgba(124, 58, 237, 0.08)",
        "shadow": "0 8px 32px rgba(0, 0, 0, 0.06)",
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
            0% {{ background-position: 0% 0%; }}
            50% {{ background-position: 100% 100%; }}
            100% {{ background-position: 0% 0%; }}
        }}

        @keyframes cardRise {{
            from {{ opacity: 0; transform: translateY(12px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        @keyframes composerFloat {{
            from {{ opacity: 0; transform: translateY(20px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        .stApp {{
            background: linear-gradient(135deg, var(--bg-secondary) 0%, var(--bg) 100%) !important;
            color: var(--text);
            font-family: "Inter", "SF Pro Display", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            letter-spacing: -0.01em;
        }}

        /* Subtle mesh gradients behind content */
        .stApp::before {{
            content: '';
            position: fixed;
            top: -10%; left: -10%; width: 50%; height: 50%;
            background: radial-gradient(circle, var(--glow-one) 0%, transparent 60%);
            z-index: -1; pointer-events: none;
            animation: ambientShift 25s ease-in-out infinite alternate;
        }}
        .stApp::after {{
            content: '';
            position: fixed;
            bottom: -10%; right: -10%; width: 50%; height: 50%;
            background: radial-gradient(circle, var(--glow-two) 0%, transparent 60%);
            z-index: -1; pointer-events: none;
            animation: ambientShift 30s ease-in-out infinite alternate-reverse;
        }}

        [data-testid="stHeader"] {{
            background: transparent !important;
        }}

        .main .block-container {{
            max-width: 1280px;
            padding-top: 3rem;
            padding-bottom: 10rem;
        }}

        [data-testid="stSidebar"] {{
            background: var(--surface-strong);
            border-right: 1px solid var(--border);
            box-shadow: 2px 0 24px rgba(0, 0, 0, 0.02);
        }}

        [data-testid="stSidebar"] * {{
            color: var(--text);
        }}

        .panel-card,
        .hero-card,
        .empty-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 1.5rem;
            box-shadow: var(--shadow);
            backdrop-filter: blur(24px);
            -webkit-backdrop-filter: blur(24px);
            animation: cardRise 0.6s cubic-bezier(0.16, 1, 0.3, 1) both;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}

        .panel-card:hover, .empty-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 12px 40px rgba(0,0,0,0.08);
        }}

        .hero-card {{
            padding: 2.5rem;
            margin-bottom: 2rem;
            background: linear-gradient(145deg, var(--surface) 0%, var(--surface-strong) 100%);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}

        .eyebrow {{
            display: inline-block;
            margin-bottom: 1rem;
            padding: 0.4rem 1rem;
            border-radius: 999px;
            background: var(--secondary);
            border: 1px solid var(--border);
            color: var(--primary);
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}

        .hero-title {{
            margin: 0;
            font-size: 2.2rem;
            font-weight: 800;
            line-height: 1.1;
            letter-spacing: -0.02em;
            color: var(--text);
            background: linear-gradient(135deg, var(--text) 0%, var(--muted) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .panel-title {{
            margin: 0 0 0.5rem 0;
            font-size: 1.15rem;
            font-weight: 600;
            color: var(--text);
        }}

        .hero-copy,
        .caption-text,
        .card-copy {{
            color: var(--muted);
            margin: 0.5rem 0 0 0;
            line-height: 1.6;
            font-size: 0.95rem;
        }}

        .hero-copy {{
            font-size: 1.1rem;
            margin-bottom: 1.5rem;
            max-width: 80%;
        }}

        .panel-card ul {{
            margin: 1rem 0 0 1.2rem;
            padding: 0;
            color: var(--text);
            font-size: 0.95rem;
        }}

        .panel-card li {{
            margin-bottom: 0.5rem;
        }}

        .status-row {{
            display: flex;
            gap: 0.6rem;
            flex-wrap: wrap;
            margin-top: 1.2rem;
        }}

        .status-pill,
        .meta-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.4rem 0.8rem;
            border-radius: 8px;
            border: 1px solid var(--border);
            background: var(--surface-strong);
            color: var(--text);
            font-size: 0.8rem;
            font-weight: 500;
        }}

        .metric-value {{
            font-size: 1.8rem;
            font-weight: 700;
            color: var(--text);
            margin: 0.3rem 0;
            letter-spacing: -0.02em;
        }}

        .metric-label {{
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}

        div[data-testid="stChatMessage"] {{
            animation: cardRise 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
            padding: 0.5rem 0;
        }}

        div[data-testid="stChatMessageContent"] {{
            background: transparent;
            padding: 0;
        }}

        div[data-testid="stChatMessage"] [data-testid="chatAvatarIcon-user"] {{
            background-color: var(--primary) !important;
        }}

        /* Universal Input Styling */
        div[data-baseweb="input"],
        div[data-baseweb="textarea"],
        div[data-baseweb="base-input"],
        div[data-baseweb="select"] > div {{
            background-color: var(--surface-strong) !important;
            border: 1px solid var(--border) !important;
            border-radius: 12px !important;
            transition: all 0.2s ease !important;
        }}

        div[data-baseweb="input"]:focus-within,
        div[data-baseweb="textarea"]:focus-within,
        div[data-baseweb="base-input"]:focus-within {{
            border-color: var(--primary) !important;
            box-shadow: 0 0 0 2px var(--glow-one) !important;
        }}

        div[data-baseweb="input"] input,
        div[data-baseweb="textarea"] textarea,
        div[data-baseweb="base-input"] textarea {{
            background-color: transparent !important;
            color: var(--text) !important;
            -webkit-text-fill-color: var(--text) !important;
        }}

        div[data-baseweb="input"] input::placeholder,
        div[data-baseweb="textarea"] textarea::placeholder,
        div[data-baseweb="base-input"] textarea::placeholder {{
            color: var(--muted) !important;
            -webkit-text-fill-color: var(--muted) !important;
        }}

        /* Icons inside inputs (like the eye icon for passwords) */
        div[data-baseweb="input"] svg {{
            fill: var(--muted) !important;
            color: var(--muted) !important;
        }}

        /* File Uploader styling */
        div[data-testid="stFileUploader"] section {{
            background-color: var(--surface-strong) !important;
            border: 1px dashed var(--border) !important;
            border-radius: 12px !important;
        }}
        
        div[data-testid="stFileUploader"] button {{
            background: linear-gradient(180deg, var(--primary) 0%, var(--accent) 100%) !important;
            color: white !important;
            border-radius: 12px !important;
            border: none !important;
            box-shadow: 0 4px 12px var(--glow-one) !important;
            font-weight: 600 !important;
            padding: 0.5rem 1.2rem !important;
            transition: transform 0.2s ease;
        }}
        
        div[data-testid="stFileUploader"] button:hover {{
            transform: translateY(-1px);
            filter: brightness(1.1);
        }}

        /* Bottom block container (Streamlit 1.30+) */
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {{
            background: transparent !important;
        }}

        /* Floating Pill Chat Input */
        [data-testid="stChatInput"] {{
            position: sticky !important;
            bottom: 2rem !important;
            z-index: 20;
            padding: 0 1rem !important;
            background: transparent !important;
            animation: composerFloat 0.6s cubic-bezier(0.16, 1, 0.3, 1) both;
        }}

        [data-testid="stChatInput"] > div {{
            width: 100% !important;
            max-width: 860px !important;
            margin: 0 auto;
            border: 1px solid var(--border) !important;
            background-color: var(--surface-strong) !important;
            border-radius: 32px !important;
            padding: 0.4rem 0.8rem !important;
            box-shadow: 0 12px 48px rgba(0, 0, 0, 0.12), 0 4px 16px rgba(0, 0, 0, 0.06) !important;
            backdrop-filter: blur(32px) saturate(180%);
            -webkit-backdrop-filter: blur(32px);
        }}
        
        /* Inner container in stChatInput must be transparent to fit the pill */
        [data-testid="stChatInput"] div[data-baseweb="textarea"],
        [data-testid="stChatInput"] div[data-baseweb="base-input"] {{
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }}

        [data-testid="stChatInput"] textarea {{
            color: var(--text) !important;
            background-color: transparent !important;
            padding-left: 0.5rem !important;
            font-size: 1.05rem !important;
        }}

        [data-testid="stChatInputSubmitButton"] button {{
            border-radius: 50% !important;
            min-width: 2.6rem !important;
            min-height: 2.6rem !important;
            background: var(--primary) !important;
            border: none !important;
            color: white !important;
            box-shadow: 0 4px 12px var(--glow-one) !important;
            transition: transform 0.2s ease, filter 0.2s ease;
        }}
        [data-testid="stChatInputSubmitButton"] button:hover {{
            transform: scale(1.05);
            filter: brightness(1.1);
        }}

        div[data-testid="stButton"] > button,
        div[data-testid="stDownloadButton"] > button,
        div[data-testid="stFormSubmitButton"] button {{
            width: 100%;
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.1);
            background: linear-gradient(180deg, var(--primary) 0%, var(--accent) 100%) !important;
            color: white !important;
            font-weight: 600;
            padding: 0.6rem 1.2rem;
            box-shadow: 0 4px 12px var(--glow-one);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}

        div[data-testid="stButton"] > button:hover,
        div[data-testid="stDownloadButton"] > button:hover,
        div[data-testid="stFormSubmitButton"] button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 6px 16px var(--glow-two);
        }}

        div[data-testid="stVerticalBlock"] div[style*="overflow: auto"] {{
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1rem;
            background: var(--surface);
        }}

        div[data-testid="stVerticalBlock"] div[style*="overflow: auto"]::-webkit-scrollbar {{
            width: 6px;
        }}

        div[data-testid="stVerticalBlock"] div[style*="overflow: auto"]::-webkit-scrollbar-thumb {{
            background: var(--muted);
            border-radius: 999px;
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
