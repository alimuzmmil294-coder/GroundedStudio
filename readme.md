# Grounded Studio — AI Research Assistant

A Streamlit application inspired by NotebookLM. Upload your own documents, ask source-grounded questions, generate summaries and quizzes, and create a two-host audio overview.

## Features

- Create, rename and delete local notebooks.
- Upload PDF, DOCX, TXT and Markdown documents.
- Paste text as a source.
- Extract text, split it into overlapping chunks, and create Gemini embeddings.
- Ask questions using retrieval-augmented generation (RAG).
- Display source markers and a source legend with answers.
- Generate brief, standard or detailed summaries.
- Generate 5–10 multiple-choice quiz questions at Easy, Medium or Hard difficulty.
- Score quiz attempts and show explanations.
- Generate two-host podcast scripts and convert them to MP3 with Edge TTS.
- Download summaries, podcast transcripts and audio.
- Persist notebooks, sources, messages and generated content locally.

## Technology

- Python
- Streamlit
- Google Gemini API (`google-genai`)
- Gemini Embeddings (`gemini-embedding-001`)
- NumPy cosine similarity retrieval
- PyMuPDF is not required; PDF extraction uses `pypdf`
- `python-docx`
- `edge-tts`

## Requirements

- Python 3.10 or newer
- A Google Gemini API key with access to the selected generation and embedding models
- Internet connection for Gemini API and Edge TTS

## Setup

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the application

```bash
streamlit run app.py
```

Enter your Gemini API key in the sidebar. Alternatively, set it as an environment variable.

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
streamlit run app.py
```

macOS/Linux:

```bash
export GEMINI_API_KEY="YOUR_API_KEY"
streamlit run app.py
```

## How to use

1. Start the app and create a notebook from the sidebar.
2. Open **Sources** and upload one or more documents, or paste text.
3. Select **Process uploaded files**. The app extracts text and creates embeddings.
4. Open **Ask** to question your notebook.
5. Use **Summary** to generate a study summary.
6. Use **Quiz** to create and attempt multiple-choice questions.
7. Use **Audio overview** to generate a two-host script and optionally create an MP3.
8. Use **History** to review saved conversation activity.

## Project structure

```text
grounded_studio/
├── app.py
├── readme.md
└── requirements.txt
```

At runtime, the application creates a `data/` directory containing notebook JSON files and uploaded-source metadata/content is represented in notebook records. The original uploaded bytes are processed in memory and are not retained as original files.

## Important implementation notes and limitations

- This is a learning-oriented, single-user/local prototype, not a production multi-user service.
- There is no real user authentication or authorization. Do not expose this app publicly with private documents.
- Notebook records and embeddings are stored locally as JSON. Large collections can make these files slow and large; a production version should use a database and a persistent vector store.
- Retrieval uses Gemini embeddings and in-process NumPy cosine similarity, not a dedicated vector database.
- Summary, quiz and podcast generation use a limited selection of the first 40/35 stored chunks to control prompt size. For large notebooks, implement map-reduce summarization or retrieve relevant chunks.
- Source markers refer to retrieved chunks, not guaranteed exact page/line citations. PDF page labels are preserved in extracted text when available, but citations should be improved for production.
- Scanned/image-only PDFs may return no text. Add OCR for those documents.
- Audio generation requires an internet connection and Edge TTS availability. Audio is generated on demand and is not persisted after the current Streamlit interaction.
- Gemini model availability, API quotas, pricing and model names can change. Update `DEFAULT_MODEL` and `EMBED_MODEL` in `app.py` if needed.
- AI output can be inaccurate. Verify important information against original sources.
- Protect your API key. For deployment, use Streamlit secrets or environment variables rather than hardcoding it.

## Suggested next improvements

- Proper authentication and per-user data isolation.
- Persistent ChromaDB/FAISS or managed vector database.
- Page-level citations with clickable source previews.
- OCR for scanned PDFs.
- Better conversational memory and source filtering.
- Persist generated MP3 files and quiz attempt history.
- Background jobs for large uploads and audio generation.
- Automated tests and deployment configuration.

## License

Add a license before redistributing this project.
