from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import logging
import os
import re
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

logger = logging.getLogger(__name__)

TEXT_MODEL_NAME = "gemini-2.5-flash"
DEFAULT_IMAGE_MODEL = "runwayml/stable-diffusion-v1-5"
AUDIO_MODEL_NAME = "eleven_multilingual_v2"
DEFAULT_VOICE_ID = "pNInz6obpgDQGcFmaJgB"
GEMINI_SYSTEM_INSTRUCTION = (
    "You are a helpful multimodal AI assistant inside a Streamlit application. "
    "Answer clearly, directly, and professionally. When document context is provided, ground the answer in that context "
    "and say when the answer is based on the uploaded PDF. If the PDF context is insufficient, say so briefly. "
    "Keep summaries well structured and concise unless the user asks for more detail."
)

IMAGE_MODELS: dict[str, dict[str, Any]] = {
    "runwayml/stable-diffusion-v1-5": {
        "label": "Stable Diffusion v1.5",
        "description": "Balanced quality for detailed prompts.",
        "steps": 28,
        "guidance_scale": 7.5,
        "height": 512,
        "width": 512,
    },
    "stabilityai/sdxl-turbo": {
        "label": "SDXL Turbo",
        "description": "Faster preview generation with fewer steps.",
        "steps": 2,
        "guidance_scale": 0.0,
        "height": 512,
        "width": 512,
    },
}

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)

_image_pipelines: dict[str, Any] = {}
_image_pipeline_errors: dict[str, str] = {}
_gemini_clients: dict[str, Any] = {}

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
}


def _tokenize_text(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"\b[a-zA-Z0-9]{2,}\b", text.lower())
        if token not in STOPWORDS
    ]


@dataclass
class FastKeywordRetriever:
    docs: list[Any]
    k: int = 4
    strategy: str = "fast-keyword"

    def __post_init__(self) -> None:
        self.chunk_count = len(self.docs)
        self.page_count = len({doc.metadata.get("page", idx) for idx, doc in enumerate(self.docs)})

    def _score_document(self, query: str, doc: Any) -> float:
        query_tokens = _tokenize_text(query)
        if not query_tokens:
            return 0.0

        doc_text = str(getattr(doc, "page_content", "") or "")
        doc_tokens = _tokenize_text(doc_text)
        if not doc_tokens:
            return 0.0

        doc_counter = Counter(doc_tokens)
        token_overlap = sum(min(doc_counter[token], 2) for token in query_tokens)
        normalized_text = " ".join(doc_tokens)
        phrase_bonus = 4 if query.lower().strip() in doc_text.lower() else 0
        adjacency_bonus = 1 if any(token in normalized_text for token in query_tokens[:2]) else 0
        return float(token_overlap + phrase_bonus + adjacency_bonus)

    def invoke(self, query: str) -> list[Any]:
        scored_docs: list[tuple[float, int, Any]] = []
        for index, doc in enumerate(self.docs):
            score = self._score_document(query, doc)
            scored_docs.append((score, index, doc))

        ranked_docs = sorted(scored_docs, key=lambda item: (item[0], -item[1]), reverse=True)
        selected = [doc for score, _, doc in ranked_docs if score > 0][: self.k]
        if selected:
            return selected
        return self.docs[: self.k]


def _normalize_document_text(text: str) -> str:
    cleaned = text.replace("\x00", " ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _result(
    *,
    ok: bool,
    kind: str,
    content: str = "",
    path: str = "",
    error: str = "",
    model: str = "",
    latency: float = 0.0,
    meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    return {
        "ok": ok,
        "kind": kind,
        "content": content,
        "path": path,
        "error": error,
        "model": model,
        "latency": latency,
        "meta": meta or {},
    }


def _create_artifact_path(prefix: str, suffix: str) -> Path:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    return ARTIFACTS_DIR / f"{prefix}-{timestamp}-{uuid4().hex[:8]}{suffix}"


def setup_rag_components(pdf_bytes: bytes):
    if not pdf_bytes:
        logger.warning("Skipping RAG setup because the uploaded PDF was empty.")
        return None

    temp_file_path: Optional[str] = None
    try:
        from langchain_community.document_loaders import PyPDFLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(pdf_bytes)
            temp_file_path = temp_file.name

        loader = PyPDFLoader(temp_file_path)
        documents = loader.load()
        if not documents:
            logger.warning("The uploaded PDF did not yield any readable pages.")
            return None

        cleaned_documents = []
        for document in documents:
            normalized_text = _normalize_document_text(str(getattr(document, "page_content", "") or ""))
            if len(normalized_text) < 20:
                continue
            document.page_content = normalized_text
            cleaned_documents.append(document)

        if not cleaned_documents:
            logger.warning("The uploaded PDF did not contain enough readable text after cleanup.")
            return None

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1400,
            chunk_overlap=220,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(cleaned_documents)
        retriever = FastKeywordRetriever(chunks or documents, k=4)
        logger.info(
            "Fast RAG retriever created with %s chunks across %s pages.",
            retriever.chunk_count,
            retriever.page_count,
        )
        return retriever
    except Exception as exc:
        logger.exception("Error during RAG setup: %s", exc)
        return None
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)


def _resolve_gemini_api_key(api_key: str = "") -> str:
    return (
        api_key.strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )


def get_gemini_client(api_key: str = "") -> tuple[Optional[Any], Optional[str]]:
    resolved_key = _resolve_gemini_api_key(api_key)
    if not resolved_key:
        return None, "Gemini API key not found. Add GEMINI_API_KEY to your environment or paste it in the sidebar."

    if resolved_key in _gemini_clients:
        return _gemini_clients[resolved_key], None

    try:
        from google import genai

        client = genai.Client(api_key=resolved_key)
        _gemini_clients[resolved_key] = client
        return client, None
    except ImportError:
        return None, "Google Gen AI SDK is not installed. Run `pip install google-genai`."
    except Exception as exc:
        logger.exception("Failed to initialize Gemini client: %s", exc)
        return None, f"Could not initialize Gemini client. {exc}"


def _clean_output(text: str, prompt: str) -> str:
    cleaned = text.strip()
    prompt_clean = prompt.strip().lower()
    if cleaned.lower().startswith(prompt_clean):
        cleaned = cleaned[len(prompt) :].strip(" :\n\t")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned or text.strip()


def _reduce_repetitions(text: str) -> str:
    if not text:
        return text

    pattern = re.compile(r"((?:\b[\w'-]+\b[, ]+){1,6})(?:\1){2,}", re.IGNORECASE)
    while True:
        match = pattern.search(text)
        if not match:
            break
        phrase = match.group(1).strip(", ")
        text = text[: match.start()] + phrase + text[match.end() :]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    pruned = []
    seen = set()
    for sentence in sentences:
        stripped = sentence.strip()
        if not stripped:
            continue
        key = re.sub(r"\s+", " ", stripped.lower())
        if key in seen:
            continue
        seen.add(key)
        pruned.append(stripped)
    if pruned:
        text = " ".join(pruned)

    words = text.split()
    if len(words) > 140:
        text = " ".join(words[:140])
    return text.strip()


def _normalize_query(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _prepare_short_term_memory(memory: Optional[list[dict[str, Any]]], limit: int = 6) -> list[dict[str, str]]:
    if not memory:
        return []

    prepared: list[dict[str, str]] = []
    for item in memory:
        role = item.get("role", "")
        content = str(item.get("content", "")).strip()
        kind = item.get("kind", "text")
        if role not in {"user", "assistant"} or not content or kind == "error":
            continue
        prepared.append({"role": role, "content": content[:400]})
    return prepared[-limit:]


def _format_memory_context(memory: list[dict[str, str]]) -> str:
    if not memory:
        return ""
    return "\n".join(
        f"{'User' if item['role'] == 'user' else 'Assistant'}: {item['content']}"
        for item in memory
    )


def _recent_user_topics(memory: list[dict[str, str]], limit: int = 3) -> list[str]:
    topics = [item["content"] for item in memory if item["role"] == "user"]
    return topics[-limit:]


def _common_text_response(
    query: str,
    memory: list[dict[str, str]],
    retriever_active: bool,
) -> Optional[str]:
    normalized = _normalize_query(query)
    if not normalized:
        return None

    greetings = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "hola",
        "hii",
    }
    if normalized in greetings:
        return (
            "Hello! I can help with text answers, PDF-grounded responses, image prompts, "
            "and audio generation. Ask me anything to get started."
        )

    if normalized in {"how are you", "how are you doing"}:
        return "I'm ready to help. You can ask a question, upload a PDF, or switch to image or audio mode."

    if "thank you" in normalized or normalized == "thanks":
        return "You're welcome. If you want, I can also remember the last few text exchanges in this session."

    capability_phrases = {
        "what can you do",
        "help",
        "how can you help",
        "features",
        "capabilities",
    }
    if any(phrase in normalized for phrase in capability_phrases):
        rag_status = "enabled" if retriever_active else "optional"
        return (
            "I support three workflows: text generation with Gemini 2.5 Flash, image generation, and audio generation. "
            f"For text mode, PDF-based RAG is currently {rag_status}, and I keep short-term memory "
            "from recent chat turns in this session."
        )

    if "who are you" in normalized or "what are you" in normalized:
        return (
            "I'm your multimodal AI assistant for this app. I can answer text questions, use uploaded PDFs "
            "for context, generate images, and create speech audio."
        )

    if "how to use" in normalized or "how do i use" in normalized:
        return (
            "Pick a mode from the sidebar, add your Gemini API key in text mode, enter a prompt, and submit it. "
            "You can also upload a PDF to ground answers. Image and audio modes return downloadable results."
        )

    if "pdf" in normalized and ("upload" in normalized or "document" in normalized or "rag" in normalized):
        return (
            "Upload a PDF in text mode from the sidebar. The app creates cleaned local chunks, retrieves the most "
            "relevant ones, and sends them with your question to Gemini."
        )

    if "image" in normalized and ("generate" in normalized or "make" in normalized or "create" in normalized):
        return (
            "Switch to Image mode, choose a model, and describe the image you want. SDXL Turbo is faster, "
            "while Stable Diffusion v1.5 is better for more detailed outputs."
        )

    if "audio" in normalized and ("generate" in normalized or "voice" in normalized or "speech" in normalized):
        return (
            "Switch to Audio mode, add an ElevenLabs API key in the sidebar, and paste the text you want to turn "
            "into speech. The app returns an inline player and a download button."
        )

    memory_phrases = {
        "what did i ask",
        "what do you remember",
        "remember",
        "memory",
        "earlier",
        "previous question",
    }
    if any(phrase in normalized for phrase in memory_phrases):
        topics = _recent_user_topics(memory)
        if not topics:
            return "I don't have much short-term memory yet. Ask a few questions in this session and I’ll keep the recent context."
        bullets = "\n".join(f"- {topic}" for topic in topics)
        return f"From this session, I remember these recent user requests:\n{bullets}"

    return None


def _format_retrieved_context(docs: list[Any], max_chars: int = 7000) -> str:
    if not docs:
        return ""

    formatted_chunks = []
    total_chars = 0
    for index, doc in enumerate(docs, 1):
        page_number = doc.metadata.get("page")
        page_label = f"Page {page_number + 1}" if isinstance(page_number, int) else f"Chunk {index}"
        chunk_text = _normalize_document_text(str(getattr(doc, "page_content", "") or ""))
        if not chunk_text:
            continue
        chunk_text = chunk_text[:1800]
        block = f"[{page_label}]\n{chunk_text}"
        if total_chars + len(block) > max_chars and formatted_chunks:
            break
        formatted_chunks.append(block)
        total_chars += len(block)
    return "\n\n".join(formatted_chunks)


def _extract_gemini_text(response: Any) -> str:
    text = getattr(response, "text", "") or ""
    if text:
        return text

    candidates = getattr(response, "candidates", None) or []
    parts: list[str] = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            part_text = getattr(part, "text", "") or ""
            if part_text:
                parts.append(part_text)
    return "\n".join(parts).strip()


def generate_text_response(
    query: str,
    retriever=None,
    memory: Optional[list[dict[str, Any]]] = None,
    api_key: str = "",
) -> dict[str, Any]:
    final_query = query.strip()
    if not final_query:
        return _result(ok=False, kind="text", error="Please enter a text prompt.")

    short_term_memory = _prepare_short_term_memory(memory)
    common_response = _common_text_response(
        final_query,
        short_term_memory,
        retriever_active=bool(retriever),
    )
    if common_response:
        return _result(
            ok=True,
            kind="text",
            content=common_response,
            model="session-memory",
            meta={
                "rag_used": bool(retriever),
                "source_count": 0,
                "memory_used": bool(short_term_memory),
            },
        )

    gemini_client, load_error = get_gemini_client(api_key)
    if load_error or gemini_client is None:
        return _result(ok=False, kind="text", error=load_error or "Text model unavailable.")

    start = time.perf_counter()
    try:
        from google.genai import types

        source_count = 0
        memory_context = _format_memory_context(short_term_memory)
        prompt_parts = []
        if retriever:
            docs = retriever.invoke(final_query)
            source_count = len(docs)
            context = _format_retrieved_context(docs)
            prompt_parts.append(
                "Use the available conversation memory and uploaded PDF context to answer the user's latest question."
            )
            if memory_context:
                prompt_parts.append(f"Recent conversation:\n{memory_context}")
            if context:
                prompt_parts.append(f"Retrieved PDF context:\n{context}")
            prompt_parts.append(f"User question:\n{final_query}")
            prompt = "\n\n".join(prompt_parts)
        else:
            if memory_context:
                prompt_parts.append("Use the recent conversation context when it helps answer the user's latest message.")
                prompt_parts.append(f"Recent conversation:\n{memory_context}")
                prompt_parts.append(f"User question:\n{final_query}")
                prompt = "\n\n".join(prompt_parts)
            else:
                prompt = final_query

        response = gemini_client.models.generate_content(
            model=TEXT_MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=GEMINI_SYSTEM_INSTRUCTION,
                temperature=0.3,
                max_output_tokens=700,
            ),
        )
        result_text = _extract_gemini_text(response)

        result_text = _clean_output(result_text, final_query)
        result_text = _reduce_repetitions(result_text)

        return _result(
            ok=True,
            kind="text",
            content=result_text or "Model returned an empty response.",
            model=TEXT_MODEL_NAME,
            latency=time.perf_counter() - start,
            meta={
                "rag_used": bool(retriever),
                "source_count": source_count,
                "memory_used": bool(short_term_memory),
            },
        )
    except Exception as exc:
        logger.exception("Error during text generation: %s", exc)
        return _result(
            ok=False,
            kind="text",
            error=f"Could not generate a text response. {exc}",
            model=TEXT_MODEL_NAME,
            latency=time.perf_counter() - start,
        )


def get_image_pipeline(model_id: str = DEFAULT_IMAGE_MODEL) -> tuple[Any, Optional[str]]:
    if model_id in _image_pipelines:
        return _image_pipelines[model_id], None

    if model_id in _image_pipeline_errors:
        return None, _image_pipeline_errors[model_id]

    import torch
    from diffusers import AutoPipelineForText2Image

    logger.info("Loading image model: %s", model_id)
    try:
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
        )
        if hasattr(pipe, "safety_checker"):
            pipe.safety_checker = None
        if hasattr(pipe, "requires_safety_checker"):
            pipe.requires_safety_checker = False

        if torch.cuda.is_available():
            pipe = pipe.to("cuda")
        else:
            pipe.enable_attention_slicing()

        _image_pipelines[model_id] = pipe
        return pipe, None
    except Exception as exc:
        logger.error("Error loading image pipeline for %s: %s", model_id, exc)
        error_message = (
            f"Image model '{model_id}' is unavailable. Make sure the weights can be downloaded "
            "from Hugging Face on first run or are already cached locally."
        )
        _image_pipeline_errors[model_id] = error_message
        return None, error_message


def generate_image(prompt: str, model_id: str = DEFAULT_IMAGE_MODEL) -> dict[str, Any]:
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        return _result(ok=False, kind="image", error="Please enter an image prompt.")

    pipe, load_error = get_image_pipeline(model_id)
    if load_error or pipe is None:
        return _result(ok=False, kind="image", error=load_error or "Image model unavailable.")

    settings = IMAGE_MODELS.get(model_id, IMAGE_MODELS[DEFAULT_IMAGE_MODEL])
    start = time.perf_counter()
    try:
        output = pipe(
            prompt=cleaned_prompt,
            num_inference_steps=settings["steps"],
            guidance_scale=settings["guidance_scale"],
            height=settings["height"],
            width=settings["width"],
        )
        image = output.images[0]
        image_path = _create_artifact_path("image", ".png")
        image.save(image_path)

        return _result(
            ok=True,
            kind="image",
            path=str(image_path),
            model=model_id,
            latency=time.perf_counter() - start,
            meta={
                "height": settings["height"],
                "width": settings["width"],
                "steps": settings["steps"],
            },
        )
    except Exception as exc:
        logger.exception("Error generating image: %s", exc)
        return _result(
            ok=False,
            kind="image",
            error=f"Could not generate the image. {exc}",
            model=model_id,
            latency=time.perf_counter() - start,
        )


def generate_audio(text_to_speak: str, api_key: str = "", voice_id: str = DEFAULT_VOICE_ID) -> dict[str, Any]:
    cleaned_text = text_to_speak.strip()
    if not cleaned_text:
        return _result(ok=False, kind="audio", error="Please enter text for speech synthesis.")

    resolved_key = api_key.strip() or os.getenv("ELEVENLABS_API_KEY", "")
    if not resolved_key or len(resolved_key) < 10:
        return _result(
            ok=False,
            kind="audio",
            error="ElevenLabs API key not found. Add ELEVENLABS_API_KEY to your environment or paste it in the sidebar.",
            model=AUDIO_MODEL_NAME,
        )

    start = time.perf_counter()
    try:
        from elevenlabs.client import ElevenLabs

        client = ElevenLabs(api_key=resolved_key)
        audio_stream = client.text_to_speech.convert(
            voice_id=voice_id,
            model_id=AUDIO_MODEL_NAME,
            text=cleaned_text,
        )
        audio_bytes = b"".join(audio_stream)
        audio_path = _create_artifact_path("audio", ".mp3")
        with open(audio_path, "wb") as file_obj:
            file_obj.write(audio_bytes)

        return _result(
            ok=True,
            kind="audio",
            path=str(audio_path),
            model=AUDIO_MODEL_NAME,
            latency=time.perf_counter() - start,
            meta={"voice_id": voice_id},
        )
    except Exception as exc:
        logger.exception("Error generating audio: %s", exc)
        message = str(exc)
        if "401" in message:
            message = "Unauthorized request. Check your ElevenLabs API key."
        elif "Unusual activity detected" in message:
            message = "ElevenLabs temporarily blocked the request. Try again later."
        else:
            message = f"Could not generate audio. {exc}"

        return _result(
            ok=False,
            kind="audio",
            error=message,
            model=AUDIO_MODEL_NAME,
            latency=time.perf_counter() - start,
        )
