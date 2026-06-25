# YouTube Video RAG Chatbot

Paste a YouTube link, and ask anything about the video — "explain in simple words,"
"summarize this," "what does the speaker say about X" — and get answers grounded
in the actual transcript.

## How it works (the RAG pipeline)

1. **Transcript extraction** — `youtube-transcript-api` pulls the video's captions.
2. **Chunking** — the transcript is split into ~1000-character overlapping chunks
   so the model only sees relevant pieces, not the whole transcript every time.
3. **Embeddings** — each chunk is converted into a vector using a free, local
   HuggingFace model (`sentence-transformers/all-MiniLM-L6-v2`). No API key, no
   per-call cost.
4. **Vector store** — chunks are indexed in FAISS (in-memory, per session).
5. **Retrieval + generation** — when you ask a question, the top 4 most relevant
   chunks are retrieved and sent to Groq's Llama/GPT-OSS models, which answer
   using only that context.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Get a free Groq API key at [console.groq.com/keys](https://console.groq.com/keys),
then either:
- paste it into the sidebar field when the app is running, or
- copy `.env.example` to `.env` and put it in there: `GROQ_API_KEY=gsk_...`

Run it:

```bash
streamlit run app.py
```

The first time you process a video, it downloads the small embedding model
(~90 MB) from Hugging Face — that requires internet access but no account or key.

## Notes & troubleshooting

- **"Captions are disabled" / "No transcript found"** — the video genuinely has
  no captions (auto-generated or manual). Try a different video; this library
  can't transcribe audio itself.
- **Blocked / rate-limited requests** — YouTube sometimes blocks requests from
  cloud server IPs (e.g. if you deploy this to Streamlit Community Cloud). It
  usually works fine from a home/laptop connection. If you deploy it and hit
  this, you'd need a proxy — see the `youtube-transcript-api` docs for
  `ProxyConfig`.
- **"Model decommissioned" error from Groq** — Groq periodically retires
  models. Check [console.groq.com/docs/models](https://console.groq.com/docs/models)
  for current model IDs and update the `GROQ_MODELS` list at the top of `app.py`.
- Long videos (2+ hours) will have long transcripts — the chunking handles this
  fine, but the first embedding pass will take a bit longer.

## Ideas to extend this

- Show the timestamp(s) a chunk came from, and let answers link back to that
  point in the video (the transcript API returns `start`/`duration` per snippet).
- Add conversational memory so follow-up questions like "what about earlier?"
  work without restating context.
- Support multiple videos at once (e.g. compare two talks on the same topic).
- Swap FAISS for a persistent store (Chroma, Pinecone) if you want the index
  to survive across app restarts.
- Add a "show sources" expander under each answer with the retrieved chunks.
