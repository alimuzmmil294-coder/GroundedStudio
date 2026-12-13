"""
Grounded Studio — a Streamlit-based, source-grounded AI research assistant.

Run:
    pip install -r requirements.txt
    streamlit run app.py

Set GEMINI_API_KEY in your environment, or enter it in the app sidebar.
Local data is stored in ./data at runtime.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from docx import Document
from google import genai
from google.genai import types
from pypdf import PdfReader

APP_NAME = "Grounded Studio"
DATA_DIR = Path("data")
NOTEBOOKS_DIR = DATA_DIR / "notebooks"
UPLOADS_DIR = DATA_DIR / "uploads"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1100
CHUNK_OVERLAP = 180

for folder in (NOTEBOOKS_DIR, UPLOADS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title=APP_NAME, page_icon="📚", layout="wide")


# ----------------------------- Persistence ---------------------------------
def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def notebook_path(notebook_id: str) -> Path:
    return NOTEBOOKS_DIR / f"{notebook_id}.json"


def load_notebooks() -> list[dict]:
    items = []
    for path in NOTEBOOKS_DIR.glob("*.json"):
        data = read_json(path, {})
        if data.get("id"):
            items.append(data)
    return sorted(items, key=lambda x: x.get("updated_at", ""), reverse=True)


def save_notebook(nb: dict) -> None:
    nb["updated_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(notebook_path(nb["id"]), nb)


def new_notebook(name: str) -> dict:
    now = datetime.now().isoformat(timespec="seconds")
    nb = {
        "id": uuid.uuid4().hex[:12],
        "name": name.strip() or "Untitled notebook",
        "created_at": now,
        "updated_at": now,
        "sources": [],
        "chunks": [],
        "messages": [],
        "summaries": [],
        "quizzes": [],
        "podcasts": [],
    }
    save_notebook(nb)
    return nb


# ----------------------------- Document parsing ----------------------------
def extract_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        import io
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {i}]\n{text}")
        return "\n\n".join(pages)
    if suffix == ".docx":
        import io
        doc = Document(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(paragraphs)
    if suffix in {".txt", ".md", ".markdown"}:
        return content.decode("utf-8", errors="replace")
    raise ValueError("Supported formats: PDF, DOCX, TXT and Markdown.")


def split_into_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + int(size * 0.65), end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def source_id(filename: str, content: bytes) -> str:
    return hashlib.sha256(filename.encode() + content).hexdigest()[:16]


# ----------------------------- Gemini helpers ------------------------------
def get_client(api_key: str):
    if not api_key:
        raise ValueError("Add your Gemini API key in the sidebar.")
    return genai.Client(api_key=api_key)


def generate(client, prompt: str, model: str = DEFAULT_MODEL) -> str:
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.25),
    )
    return (response.text or "").strip()


def embed_texts(client, texts: list[str]) -> list[list[float]]:
    vectors = []
    # Small batches avoid oversized requests.
    for start in range(0, len(texts), 16):
        batch = texts[start:start + 16]
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        vectors.extend([item.values for item in response.embeddings])
    return vectors


def embed_query(client, query: str) -> list[float]:
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return response.embeddings[0].values


def retrieve_chunks(client, nb: dict, question: str, limit: int = 6) -> list[dict]:
    chunks = nb.get("chunks", [])
    if not chunks:
        return []
    query_vector = np.asarray(embed_query(client, question), dtype=np.float32)
    scored = []
    for chunk in chunks:
        vector = chunk.get("embedding")
        if not vector:
            continue
        candidate = np.asarray(vector, dtype=np.float32)
        denom = float(np.linalg.norm(query_vector) * np.linalg.norm(candidate))
        score = float(np.dot(query_vector, candidate) / denom) if denom else 0.0
        scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [dict(item, similarity=score) for score, item in scored[:limit]]


def source_context(chunks: list[dict]) -> str:
    sections = []
    for i, chunk in enumerate(chunks, start=1):
        sections.append(
            f"[S{i}] Source: {chunk.get('source_name')} | Chunk: {chunk.get('chunk_index')}\n"
            f"{chunk.get('text', '')}"
        )
    return "\n\n".join(sections)


def citation_legend(chunks: list[dict]) -> str:
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(f"- [S{i}] {chunk.get('source_name')} (chunk {chunk.get('chunk_index')})")
    return "\n".join(lines)


def require_sources(nb: dict):
    if not nb.get("chunks"):
        st.warning("Add at least one source document to this notebook first.")
        st.stop()


# ----------------------------- UI state -------------------------------------
if "active_notebook_id" not in st.session_state:
    st.session_state.active_notebook_id = None
if "chat_input_nonce" not in st.session_state:
    st.session_state.chat_input_nonce = 0

st.title("📚 Grounded Studio")
st.caption("Your documents, one AI research workspace — ask, summarize, quiz and listen.")

with st.sidebar:
    st.header("Workspace")
    api_key = st.text_input(
        "Gemini API key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Used only by this running app. For deployment, set GEMINI_API_KEY as a secret.",
    )
    st.caption("Model: " + DEFAULT_MODEL)
    st.divider()

    notebooks = load_notebooks()
    notebook_labels = {n["id"]: n["name"] for n in notebooks}
    if st.session_state.active_notebook_id not in notebook_labels:
        st.session_state.active_notebook_id = notebooks[0]["id"] if notebooks else None

    if notebooks:
        selected_id = st.selectbox(
            "Your notebooks",
            options=list(notebook_labels),
            format_func=lambda key: notebook_labels[key],
            index=list(notebook_labels).index(st.session_state.active_notebook_id),
        )
        st.session_state.active_notebook_id = selected_id
    else:
        st.info("Create your first notebook to get started.")

    with st.expander("＋ Create notebook", expanded=not notebooks):
        new_name = st.text_input("Notebook name", placeholder="e.g. Data Science Notes")
        if st.button("Create notebook", use_container_width=True):
            nb = new_notebook(new_name)
            st.session_state.active_notebook_id = nb["id"]
            st.rerun()

    if st.session_state.active_notebook_id:
        active = next(n for n in load_notebooks() if n["id"] == st.session_state.active_notebook_id)
        st.caption(f"{len(active.get('sources', []))} sources · {len(active.get('messages', []))} messages")
        with st.expander("Notebook settings"):
            renamed = st.text_input("Rename notebook", value=active["name"])
            if st.button("Save name"):
                active["name"] = renamed.strip() or active["name"]
                save_notebook(active)
                st.rerun()
            confirm_delete = st.checkbox("I understand this permanently deletes this notebook")
            if st.button("Delete notebook", disabled=not confirm_delete, type="secondary"):
                notebook_path(active["id"]).unlink(missing_ok=True)
                import shutil
                shutil.rmtree(UPLOADS_DIR / active["id"], ignore_errors=True)
                st.session_state.active_notebook_id = None
                st.rerun()

if not st.session_state.active_notebook_id:
    st.info("Create a notebook in the sidebar to begin.")
    st.stop()

nb = read_json(notebook_path(st.session_state.active_notebook_id), {})
if not nb:
    st.error("This notebook could not be loaded. Refresh the page.")
    st.stop()

tab_sources, tab_chat, tab_summary, tab_quiz, tab_audio, tab_history = st.tabs(
    ["📎 Sources", "💬 Ask", "📝 Summary", "🧠 Quiz", "🎧 Audio overview", "🕘 History"]
)

# -------------------------------- Sources -----------------------------------
with tab_sources:
    st.subheader("Add knowledge to this notebook")
    st.write("Upload documents or paste text. The app extracts text, splits it into chunks and indexes them with Gemini embeddings.")
    uploads = st.file_uploader(
        "Upload sources",
        type=["pdf", "docx", "txt", "md", "markdown"],
        accept_multiple_files=True,
        key=f"upload_{nb['id']}",
    )
    if st.button("Process uploaded files", disabled=not uploads, type="primary"):
        try:
            client = get_client(api_key)
            existing_ids = {s["id"] for s in nb.get("sources", [])}
            added = 0
            for uploaded in uploads or []:
                raw = uploaded.getvalue()
                sid = source_id(uploaded.name, raw)
                if sid in existing_ids:
                    st.info(f"Skipped duplicate: {uploaded.name}")
                    continue
                text = extract_text(uploaded.name, raw)
                pieces = split_into_chunks(text)
                if not pieces:
                    st.warning(f"No readable text found in {uploaded.name}. Scanned PDFs may need OCR.")
                    continue
                with st.spinner(f"Indexing {uploaded.name}..."):
                    vectors = embed_texts(client, pieces)
                source_record = {
                    "id": sid, "name": uploaded.name, "characters": len(text),
                    "chunks": len(pieces), "added_at": datetime.now().isoformat(timespec="seconds"),
                }
                nb.setdefault("sources", []).append(source_record)
                for index, (piece, vector) in enumerate(zip(pieces, vectors), start=1):
                    nb.setdefault("chunks", []).append({
                        "id": f"{sid}_{index}", "source_id": sid, "source_name": uploaded.name,
                        "chunk_index": index, "text": piece, "embedding": vector,
                    })
                added += 1
            save_notebook(nb)
            st.success(f"Processed {added} new source(s).")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not process documents: {exc}")

    with st.expander("＋ Paste text"):
        pasted_title = st.text_input("Source title", value="Pasted notes")
        pasted_text = st.text_area("Paste your text here", height=160)
        if st.button("Add pasted text", disabled=not pasted_text.strip()):
            try:
                client = get_client(api_key)
                raw = pasted_text.encode("utf-8")
                sid = source_id(pasted_title, raw)
                if any(s["id"] == sid for s in nb.get("sources", [])):
                    st.info("This source already exists.")
                else:
                    pieces = split_into_chunks(pasted_text)
                    with st.spinner("Creating embeddings..."):
                        vectors = embed_texts(client, pieces)
                    nb.setdefault("sources", []).append({
                        "id": sid, "name": pasted_title, "characters": len(pasted_text),
                        "chunks": len(pieces), "added_at": datetime.now().isoformat(timespec="seconds"),
                    })
                    for index, (piece, vector) in enumerate(zip(pieces, vectors), start=1):
                        nb.setdefault("chunks", []).append({
                            "id": f"{sid}_{index}", "source_id": sid, "source_name": pasted_title,
                            "chunk_index": index, "text": piece, "embedding": vector,
                        })
                    save_notebook(nb)
                    st.success("Text source added.")
                    st.rerun()
            except Exception as exc:
                st.error(f"Could not add text: {exc}")

    st.divider()
    st.subheader(f"Sources ({len(nb.get('sources', []))})")
    if not nb.get("sources"):
        st.caption("Your uploaded documents will appear here.")
    for source in list(nb.get("sources", [])):
        col_a, col_b, col_c = st.columns([5, 2, 1])
        col_a.write(f"📄 **{source['name']}**")
        col_b.caption(f"{source['chunks']} chunks · {source['characters']:,} chars")
        if col_c.button("✕", key=f"remove_{source['id']}", help="Remove source"):
            nb["sources"] = [s for s in nb["sources"] if s["id"] != source["id"]]
            nb["chunks"] = [c for c in nb["chunks"] if c["source_id"] != source["id"]]
            save_notebook(nb)
            st.rerun()

# -------------------------------- Chat --------------------------------------
with tab_chat:
    st.subheader("Ask questions about your sources")
    st.caption("Answers are generated from retrieved document passages. Check the citations before relying on an answer.")
    for message in nb.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citations"):
                with st.expander("Sources used"):
                    st.markdown(message["citations"])

    prompt = st.chat_input("Ask something about your documents...")
    if prompt:
        try:
            require_sources(nb)
            client = get_client(api_key)
            nb.setdefault("messages", []).append({"role": "user", "content": prompt, "created_at": datetime.now().isoformat()})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Searching your sources and preparing an answer..."):
                    matches = retrieve_chunks(client, nb, prompt)
                    context = source_context(matches)
                    answer = generate(
                        client,
                        "You are a careful research assistant. Answer ONLY using the source excerpts below. "
                        "If the excerpts do not contain enough information, clearly say so. Do not invent facts. "
                        "Cite every substantive claim using [S1], [S2], etc. Preserve important nuance.\n\n"
                        f"SOURCE EXCERPTS:\n{context}\n\nQUESTION:\n{prompt}\n\nANSWER:"
                    )
                    legend = citation_legend(matches)
                    st.markdown(answer)
                    with st.expander("Sources used"):
                        st.markdown(legend or "No matching sources.")
            nb["messages"].append({
                "role": "assistant", "content": answer, "citations": legend,
                "created_at": datetime.now().isoformat(),
            })
            save_notebook(nb)
        except Exception as exc:
            st.error(f"Chat failed: {exc}")

# -------------------------------- Summary -----------------------------------
with tab_summary:
    st.subheader("Generate a source-grounded summary")
    depth = st.selectbox("Summary depth", ["Brief", "Standard", "Detailed"])
    if st.button("Generate summary", type="primary"):
        try:
            require_sources(nb)
            client = get_client(api_key)
            with st.spinner("Summarizing your sources..."):
                # Summarization uses representative source chunks to fit model context.
                chosen = nb["chunks"][:40]
                context = source_context(chosen)
                summary = generate(
                    client,
                    "Create a useful study summary using ONLY the source excerpts. "
                    "Do not add outside facts. Use headings, bullet points, key terms and important details. "
                    "Include source markers such as [S1] wherever relevant. "
                    f"Depth: {depth}. If the excerpts are incomplete, say so.\n\n{context}"
                )
            record = {"depth": depth, "content": summary, "created_at": datetime.now().isoformat()}
            nb.setdefault("summaries", []).append(record)
            save_notebook(nb)
            st.success("Summary generated.")
        except Exception as exc:
            st.error(f"Summary failed: {exc}")

    if nb.get("summaries"):
        latest = nb["summaries"][-1]
        st.markdown(latest["content"])
        st.download_button(
            "Download summary (.md)", latest["content"],
            file_name=f"{nb['name'].replace(' ', '_')}_summary.md",
            mime="text/markdown",
        )

# -------------------------------- Quiz --------------------------------------
with tab_quiz:
    st.subheader("Test your understanding")
    quiz_count = st.select_slider("Number of questions", options=[5, 6, 7, 8, 9, 10], value=5)
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    if st.button("Generate quiz", type="primary"):
        try:
            require_sources(nb)
            client = get_client(api_key)
            context = source_context(nb["chunks"][:40])
            with st.spinner("Creating your quiz..."):
                raw = generate(
                    client,
                    "Create a multiple-choice quiz based ONLY on these source excerpts. "
                    "Return valid JSON only, no markdown fences, with this shape: "
                    '{"questions":[{"question":"...","options":["A...","B...","C...","D..."],'
                    '"correct_index":0,"explanation":"...","citation":"[S1]"}]}. '
                    f"Create exactly {quiz_count} questions at {difficulty} difficulty. "
                    "correct_index must be an integer from 0 to 3. Avoid ambiguous questions.\n\n"
                    f"SOURCES:\n{context}"
                )
            match = re.search(r"\{.*\}", raw, re.S)
            quiz_data = json.loads(match.group(0) if match else raw)
            quiz_record = {
                "id": uuid.uuid4().hex[:8], "difficulty": difficulty,
                "questions": quiz_data["questions"], "created_at": datetime.now().isoformat(),
            }
            nb.setdefault("quizzes", []).append(quiz_record)
            save_notebook(nb)
            st.session_state.current_quiz_id = quiz_record["id"]
            st.rerun()
        except Exception as exc:
            st.error(f"Quiz generation failed: {exc}")

    quizzes = nb.get("quizzes", [])
    current_id = st.session_state.get("current_quiz_id")
    quiz = next((q for q in reversed(quizzes) if q["id"] == current_id), quizzes[-1] if quizzes else None)
    if quiz:
        st.caption(f"{quiz['difficulty']} difficulty · {len(quiz['questions'])} questions")
        with st.form(f"quiz_form_{quiz['id']}"):
            answers = {}
            for i, question in enumerate(quiz["questions"]):
                st.markdown(f"**{i + 1}. {question['question']}**")
                options = question.get("options", [])
                answers[i] = st.radio(
                    "Choose one", options, index=None, key=f"{quiz['id']}_q{i}",
                    label_visibility="collapsed",
                )
            submitted = st.form_submit_button("Submit answers", type="primary")
        if submitted:
            correct = 0
            for i, question in enumerate(quiz["questions"]):
                options = question.get("options", [])
                selected = answers.get(i)
                correct_index = int(question.get("correct_index", 0))
                is_correct = selected is not None and options.index(selected) == correct_index
                correct += int(is_correct)
                st.markdown(f"**Question {i + 1}: {'✅ Correct' if is_correct else '❌ Incorrect'}**")
                st.caption(question.get("explanation", ""))
                if question.get("citation"):
                    st.caption(f"Reference: {question['citation']}")
            st.success(f"Your score: {correct}/{len(quiz['questions'])} ({correct / max(len(quiz['questions']), 1) * 100:.0f}%)")

# -------------------------------- Audio -------------------------------------
with tab_audio:
    st.subheader("Audio overview")
    st.write("Generate a two-host conversational study overview from your sources, then convert it to speech.")
    audio_length = st.selectbox("Podcast length", ["Short (2–3 minutes)", "Medium (4–6 minutes)", "Long (7–10 minutes)"])
    if st.button("Generate podcast script", type="primary"):
        try:
            require_sources(nb)
            client = get_client(api_key)
            context = source_context(nb["chunks"][:35])
            with st.spinner("Writing a two-host discussion..."):
                script = generate(
                    client,
                    "Write an engaging educational podcast conversation between HOST 1 and HOST 2. "
                    "Use ONLY the provided sources; do not invent facts. Explain concepts clearly, "
                    "use natural transitions, and include source markers in a short show-notes section. "
                    f"Target length: {audio_length}.\n\nSOURCES:\n{context}"
                )
            record = {"id": uuid.uuid4().hex[:8], "script": script, "audio": None,
                      "created_at": datetime.now().isoformat()}
            nb.setdefault("podcasts", []).append(record)
            save_notebook(nb)
            st.session_state.current_podcast_id = record["id"]
            st.rerun()
        except Exception as exc:
            st.error(f"Podcast script generation failed: {exc}")

    podcasts = nb.get("podcasts", [])
    podcast_id = st.session_state.get("current_podcast_id")
    podcast = next((p for p in reversed(podcasts) if p["id"] == podcast_id), podcasts[-1] if podcasts else None)
    if podcast:
        st.markdown(podcast["script"])
        st.download_button(
            "Download transcript (.md)", podcast["script"],
            file_name=f"{nb['name'].replace(' ', '_')}_podcast.md", mime="text/markdown",
        )
        if st.button("Convert script to MP3"):
            try:
                import asyncio
                import edge_tts
                # A simple alternating-host implementation; split on host labels.
                lines = re.split(r"(?=HOST\s*[12]\s*:)", podcast["script"], flags=re.I)
                async def make_audio():
                    combined = bytearray()
                    for line in lines:
                        clean = re.sub(r"^HOST\s*[12]\s*:\s*", "", line.strip(), flags=re.I)
                        clean = re.sub(r"\[[^\]]+\]", "", clean).strip()
                        if not clean:
                            continue
                        host_two = bool(re.match(r"HOST\s*2", line.strip(), re.I))
                        voice = "en-US-GuyNeural" if host_two else "en-US-JennyNeural"
                        communicate = edge_tts.Communicate(clean, voice)
                        async for chunk in communicate.stream():
                            if chunk["type"] == "audio":
                                combined.extend(chunk["data"])
                    return bytes(combined)
                with st.spinner("Generating speech audio..."):
                    audio_bytes = asyncio.run(make_audio())
                podcast["audio"] = None  # audio is offered in this session below
                save_notebook(nb)
                st.audio(audio_bytes, format="audio/mp3")
                st.download_button(
                    "Download podcast (.mp3)", audio_bytes,
                    file_name=f"{nb['name'].replace(' ', '_')}_podcast.mp3",
                    mime="audio/mpeg",
                )
            except Exception as exc:
                st.error(f"Audio generation failed: {exc}. You can still download the transcript.")

# -------------------------------- History -----------------------------------
with tab_history:
    st.subheader("Notebook activity")
    st.write(f"**Sources:** {len(nb.get('sources', []))}")
    st.write(f"**Chat messages:** {len(nb.get('messages', []))}")
    st.write(f"**Summaries:** {len(nb.get('summaries', []))}")
    st.write(f"**Quizzes:** {len(nb.get('quizzes', []))}")
    st.write(f"**Podcast scripts:** {len(nb.get('podcasts', []))}")
    if nb.get("messages"):
        st.divider()
        st.markdown("#### Conversation history")
        for msg in nb["messages"]:
            with st.expander(f"{msg['role'].title()} · {msg.get('created_at', '')[:16]}"):
                st.markdown(msg["content"])
                if msg.get("citations"):
                    st.caption(msg["citations"])
    if st.button("Clear chat history"):
        nb["messages"] = []
        save_notebook(nb)
        st.rerun()

st.caption("Grounded Studio · Local-first prototype. AI output can be incorrect; verify important information against the original sources.")
