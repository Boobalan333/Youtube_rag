import os
import re
import math
from collections import Counter

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎥", layout="wide")

# Groq model IDs change over time as new ones are released and old ones retired.
# If one of these throws a "model decommissioned" error, check
# https://console.groq.com/docs/models for the current list.
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

class BM25:
    """A pure-Python implementation of the BM25 retrieval algorithm.
    Used for vectorless, keyword-based document ranking.
    """
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.doc_len = [len(self.tokenize(doc["text"])) for doc in corpus]
        self.avg_doc_len = sum(self.doc_len) / len(corpus) if corpus else 0
        self.doc_freqs = []
        self.idf = {}
        self.initialize()

    def tokenize(self, text):
        # Clean and split into lowercase words
        return re.findall(r'\b\w+\b', text.lower())

    def initialize(self):
        nd = {}  # Document frequency for each term
        for doc in self.corpus:
            tokens = self.tokenize(doc["text"])
            self.doc_freqs.append(Counter(tokens))
            for term in set(tokens):
                nd[term] = nd.get(term, 0) + 1
        
        num_docs = len(self.corpus)
        for term, freq in nd.items():
            # Standard BM25 IDF formula
            self.idf[term] = math.log((num_docs - freq + 0.5) / (freq + 0.5) + 1.0)

    def get_score(self, query_tokens, doc_idx):
        score = 0.0
        doc_freq = self.doc_freqs[doc_idx]
        d_len = self.doc_len[doc_idx]
        for term in query_tokens:
            if term not in doc_freq:
                continue
            tf = doc_freq[term]
            idf = self.idf.get(term, 0.0)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * (d_len / self.avg_doc_len))
            score += idf * (numerator / denominator)
        return score

    def retrieve(self, query, k=4):
        query_tokens = self.tokenize(query)
        scores = []
        for i in range(len(self.corpus)):
            score = self.get_score(query_tokens, i)
            scores.append((score, self.corpus[i]))
        # Sort by score descending
        scores.sort(key=lambda x: x[0], reverse=True)
        # Return top k chunks
        return [doc for score, doc in scores[:k]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_video_id(url: str):
    """Pull an 11-character YouTube video ID out of common URL formats:
    watch?v=, youtu.be/, /embed/, /shorts/ — with or without extra params.
    """
    pattern = r"(?:v=|/(?:embed|shorts)/|youtu\.be/)([a-zA-Z0-9_-]{11})"
    match = re.search(pattern, url)
    return match.group(1) if match else None


@st.cache_data(show_spinner=False)
def fetch_transcript(video_id: str):
    """Fetch the transcript text for a video. Returns (raw, error_message)."""
    try:
        ytt_api = YouTubeTranscriptApi()
        try:
            fetched = ytt_api.fetch(video_id, languages=["en", "en-US", "en-GB"])
        except NoTranscriptFound:
            # No English track — fall back to whatever language exists.
            transcripts = ytt_api.list(video_id)
            first_transcript = next(iter(transcripts))
            fetched = first_transcript.fetch()

        raw = fetched.to_raw_data()
        if not raw:
            return None, "The transcript came back empty for this video."
        return raw, None

    except TranscriptsDisabled:
        return None, "Captions are disabled for this video."
    except NoTranscriptFound:
        return None, "No transcript is available for this video in any language."
    except VideoUnavailable:
        return None, "This video is unavailable (private, deleted, or region-locked)."
    except Exception as e:
        message = str(e)
        if "block" in type(e).__name__.lower() or "block" in message.lower():
            return None, (
                "YouTube blocked this request. This happens often when an app "
                "runs on a cloud server's IP. Try running it locally, or try "
                "again in a little while."
            )
        return None, f"Couldn't fetch the transcript: {message}"


def chunk_raw_transcript(raw_data, chunk_size=1000, chunk_overlap=150):
    chunks = []
    current_chunk_items = []
    current_char_count = 0
    
    for item in raw_data:
        text = item.get("text", "")
        current_chunk_items.append(item)
        current_char_count += len(text) + 1
        
        if current_char_count >= chunk_size:
            chunk_text = " ".join(x.get("text", "") for x in current_chunk_items).strip()
            first_start = current_chunk_items[0].get("start", 0.0)
            chunks.append({
                "text": chunk_text,
                "start": first_start
            })
            
            # Form overlap
            overlap_items = []
            overlap_char_count = 0
            for x in reversed(current_chunk_items):
                x_text = x.get("text", "")
                if overlap_char_count + len(x_text) + 1 <= chunk_overlap:
                    overlap_items.insert(0, x)
                    overlap_char_count += len(x_text) + 1
                else:
                    break
            
            current_chunk_items = overlap_items
            current_char_count = overlap_char_count
            
    if current_chunk_items:
        chunk_text = " ".join(x.get("text", "") for x in current_chunk_items).strip()
        if chunk_text:
            first_start = current_chunk_items[0].get("start", 0.0)
            chunks.append({
                "text": chunk_text,
                "start": first_start
            })
            
    return chunks


@st.cache_resource(show_spinner=False)
def build_bm25_index(raw_transcript):
    chunks = chunk_raw_transcript(raw_transcript)
    return BM25(chunks)


ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant answering questions about a YouTube video using
only its transcript below. Stay grounded in that context — if the answer truly
isn't in it, say so honestly instead of guessing.

Transcript context:
{context}

Question: {question}

Give a clear, well-organized answer in simple, easy-to-understand words."""
)


def answer_question(bm25_index, groq_api_key, model_name, question):
    retrieved_chunks = bm25_index.retrieve(question, k=4)
    context = "\n\n".join(chunk["text"] for chunk in retrieved_chunks)

    llm = ChatGroq(model=model_name, api_key=groq_api_key, temperature=0.2)
    chain = ANSWER_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, retrieved_chunks


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

DEFAULTS = {
    "bm25_index": None,
    "messages": [],
    "current_video_id": None,
    "transcript_words": 0,
    "video_start_time": 0,
    "last_retrieved_sources": [],
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Setup")
    
    # Retrieve from environment if available
    env_api_key = os.getenv("GROQ_API_KEY", "")
    if "groq_api_key" not in st.session_state:
        st.session_state["groq_api_key"] = env_api_key

    # Hide key if configured
    if st.session_state["groq_api_key"]:
        groq_api_key = st.session_state["groq_api_key"]
        st.success("🔒 Groq API Key configured and hidden.")
        if st.button("🗑️ Clear / Change API Key"):
            st.session_state["groq_api_key"] = ""
            st.rerun()
    else:
        groq_api_key = st.text_input(
            "Groq API key",
            type="password",
            value="",
            help="Free key from console.groq.com/keys",
        )
        if groq_api_key:
            st.session_state["groq_api_key"] = groq_api_key
            st.rerun()

    st.markdown("[Get a free Groq API key →](https://console.groq.com/keys)")
    model_name = st.selectbox("Model", GROQ_MODELS, index=0)

    st.divider()
    if st.button("🔄 Start over with a new video"):
        for key, value in DEFAULTS.items():
            st.session_state[key] = value
        st.session_state.pop("video_url_input", None)
        st.rerun()

    if st.session_state.get("last_retrieved_sources"):
        st.divider()
        st.subheader("📍 Sources for last answer")
        for idx, chunk in enumerate(st.session_state["last_retrieved_sources"]):
            start_time = chunk["start"]
            minutes = int(start_time // 60)
            seconds = int(start_time % 60)
            timestamp_str = f"{minutes:02d}:{seconds:02d}"
            
            snippet = chunk["text"][:100] + "..." if len(chunk["text"]) > 100 else chunk["text"]
            
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"**Source {idx + 1}** (`{timestamp_str}`):")
            with col2:
                if st.button("▶️", key=f"seek_{idx}_{int(start_time)}"):
                    st.session_state.video_start_time = int(start_time)
                    st.rerun()
            st.caption(f'"{snippet}"')

    st.divider()
    st.caption(
        "Search runs locally and fast using a vectorless BM25 keyword index. "
        "Answers are generated by Groq's free-tier Llama/GPT-OSS models."
    )


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

st.title("🎥 YouTube Video RAG Chatbot")
st.caption("Paste a YouTube link, then ask anything about the video.")

video_url = st.text_input(
    "YouTube video URL",
    placeholder="https://www.youtube.com/watch?v=...",
    key="video_url_input",
)

if video_url:
    video_id = extract_video_id(video_url)
    if not video_id:
        st.error("Couldn't find a video ID in that URL. Please check the link.")
    elif st.session_state.current_video_id != video_id:
        with st.spinner("Fetching transcript..."):
            raw_transcript, error = fetch_transcript(video_id)

        if error:
            st.error(error)
        else:
            with st.spinner("Building vectorless search index..."):
                st.session_state.bm25_index = build_bm25_index(raw_transcript)
            st.session_state.current_video_id = video_id
            st.session_state.transcript_words = sum(len(item.get("text", "").split()) for item in raw_transcript)
            st.session_state.messages = []
            st.session_state.video_start_time = 0
            st.session_state.last_retrieved_sources = []
            st.rerun()

if st.session_state.current_video_id:
    left, right = st.columns([1, 1])
    with left:
        st.video(
            f"https://www.youtube.com/watch?v={st.session_state.current_video_id}",
            start_time=st.session_state.video_start_time
        )
    with right:
        st.success(f"Ready — transcript has about {st.session_state.transcript_words} words.")
        st.markdown("**Try a quick question:**")
        c1, c2, c3 = st.columns(3)
        quick_question = None
        if c1.button("📝 Summarize"):
            quick_question = "Summarize this video in a few sentences."
        if c2.button("💡 Explain in simple words"):
            quick_question = "Explain the main idea of this video in simple words."
        if c3.button("🔑 Key takeaways"):
            quick_question = "What are the key takeaways from this video?"

    st.divider()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    typed_question = st.chat_input("Ask anything about the video...")
    question = typed_question or quick_question

    if question:
        if not groq_api_key:
            st.warning("Please add your Groq API key in the sidebar first.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer, chunks_used = answer_question(
                            st.session_state.bm25_index,
                            groq_api_key,
                            model_name,
                            question,
                        )
                        st.session_state.last_retrieved_sources = chunks_used
                    except Exception as e:
                        answer = f"Something went wrong calling Groq: {e}"
                        st.session_state.last_retrieved_sources = []
                st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.rerun()
else:
    st.info("👆 Paste a YouTube link above to get started.")
