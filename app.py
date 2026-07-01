"""
================================================================================
 PRODUCTION-READY RAG APPLICATION (Streamlit + SQLite + LlamaParse + Groq)
================================================================================
Author : Senior Python / AI Engineer (generated)
Purpose: A single-file, modular Streamlit app that implements:
    1. Configuration & environment handling (.env file via python-dotenv,
       OS environment variables, or Streamlit Secrets — no user input required)
    2. Secure user authentication (SQLite + SHA-256 password hashing)
    3. Multi-format data ingestion (JSON, Markdown, PDF)
    4. PDF parsing via LlamaParse with a PyPDF2/pdfplumber fallback
    5. Recursive character text chunking (tunable chunk_size / chunk_overlap)
    6. Persistent chunk storage in SQLite
    7. A "Database Chunk Inspector" tab to visually verify chunking
    8. Zero-dependency TF-IDF based retrieval (scikit-learn) over SQLite chunks
    9. Retrieved-chunk transparency viewer (top-K chunks shown before the answer)
   10. Groq LLM-powered conversational QA (st.chat_message UI)

 ARCHITECTURE NOTE:
    Every discrete piece of business logic lives in its own function.
    Every function has an aggressive try/except block that raises a
    st.error() message stating EXACTLY which function failed and the raw
    exception text/traceback. Nothing fails silently.
================================================================================
"""

# ==============================================================================
# BLOCK 0: IMPORTS
# ==============================================================================
import os
import io
import json
import sqlite3
import hashlib
import traceback
import tempfile
from datetime import datetime

import streamlit as st
import pandas as pd

# --- Environment variable loading (.env) ---
try:
    from dotenv import load_dotenv
    load_dotenv()  # loads variables from a local .env file into os.environ
    DOTENV_AVAILABLE = True
except ImportError:
    DOTENV_AVAILABLE = False

# --- PDF parsing fallback libraries ---
try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

# --- LlamaParse (advanced PDF parsing) ---
try:
    from llama_parse import LlamaParse
    LLAMA_PARSE_AVAILABLE = True
except ImportError:
    LLAMA_PARSE_AVAILABLE = False

# --- Groq client (LLM generation) ---
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

# --- Retrieval (zero-dependency TF-IDF via scikit-learn) ---
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# nest_asyncio is required because llama-parse uses asyncio internally and
# Streamlit's execution model can already have an event loop running.
try:
    import nest_asyncio
    nest_asyncio.apply()
except ImportError:
    pass


# ==============================================================================
# BLOCK 1: GLOBAL CONFIGURATION / CONSTANTS
# ==============================================================================
DB_PATH = "users.db"                      # single SQLite file holding both
                                           # 'users' and 'documents' tables
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
TOP_K_RETRIEVAL = 3
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"

st.set_page_config(
    page_title="RAG Pipeline | SQLite + LlamaParse + Groq",
    page_icon="📚",
    layout="wide",
)


# ==============================================================================
# BLOCK 2: DATABASE INITIALIZATION FUNCTIONS
# ==============================================================================
def get_db_connection():
    """
    Opens and returns a new SQLite connection to DB_PATH.
    Raises a RuntimeError (caught by caller) if the connection cannot be made.
    """
    try:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn
    except Exception as e:
        st.error(f"Error in function 'get_db_connection': {e}")
        raise


def init_db():
    """
    Initializes the SQLite database schema.
    Creates two tables if they do not already exist:
      - users:     (id, username UNIQUE, password_hash, created_at)
      - documents: (id, user_id, source_name, file_type, chunk_content, created_at)
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                source_name TEXT NOT NULL,
                file_type TEXT NOT NULL,
                chunk_content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            );
        """)

        conn.commit()
        conn.close()
    except Exception as e:
        st.error(f"Error in function 'init_db': {e}")


# ==============================================================================
# BLOCK 3: AUTHENTICATION FUNCTIONS
# ==============================================================================
def hash_password(password: str) -> str:
    """
    Hashes a plaintext password using SHA-256 and returns the hex digest.
    A per-app static pepper could be added here for extra defense-in-depth,
    but is intentionally left out to keep the function pure/testable.
    """
    try:
        return hashlib.sha256(password.encode("utf-8")).hexdigest()
    except Exception as e:
        st.error(f"Error in function 'hash_password': {e}")
        raise


def verify_password(password: str, password_hash: str) -> bool:
    """
    Verifies a plaintext password against a stored SHA-256 hash.
    """
    try:
        return hash_password(password) == password_hash
    except Exception as e:
        st.error(f"Error in function 'verify_password': {e}")
        return False


def create_user(username: str, password: str) -> bool:
    """
    Inserts a new user record into the 'users' table.
    Returns True on success, False if the username already exists.
    """
    try:
        if not username or not password:
            st.error("Error in function 'create_user': username/password cannot be empty.")
            return False

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (username, hash_password(password), datetime.utcnow().isoformat()),
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        st.error(f"Error in function 'create_user': Username '{username}' already exists.")
        return False
    except Exception as e:
        st.error(f"Error in function 'create_user': {e}")
        return False


def authenticate_user(username: str, password: str):
    """
    Validates login credentials.
    Returns the user's row (id, username) on success, or None on failure.
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username,),
        )
        row = cursor.fetchone()
        conn.close()

        if row is None:
            st.error("Error in function 'authenticate_user': No such user found.")
            return None

        user_id, uname, stored_hash = row
        if verify_password(password, stored_hash):
            return {"id": user_id, "username": uname}
        else:
            st.error("Error in function 'authenticate_user': Incorrect password.")
            return None
    except Exception as e:
        st.error(f"Error in function 'authenticate_user': {e}")
        return None


# ==============================================================================
# BLOCK 4: PARSING FUNCTIONS (PDF / JSON / MARKDOWN)
# ==============================================================================
def parse_pdf_with_llama(file_bytes: bytes, filename: str, llama_key: str) -> str:
    """
    Parses a PDF using the LlamaParse API (handles complex tables/charts and
    converts the document into clean markdown text).
    Raises an exception on failure so the caller can trigger the fallback.
    """
    try:
        if not LLAMA_PARSE_AVAILABLE:
            raise RuntimeError("The 'llama-parse' package is not installed.")
        if not llama_key:
            raise RuntimeError("LLAMA_PARSE_KEY is missing.")

        # LlamaParse requires a file path, so we persist the upload to a
        # temporary file on disk before invoking the parser.
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file_bytes)
            tmp_path = tmp_file.name

        parser = LlamaParse(api_key=llama_key, result_type="markdown", verbose=False)
        parsed_documents = parser.load_data(tmp_path)

        os.remove(tmp_path)

        if not parsed_documents:
            raise RuntimeError("LlamaParse returned no content.")

        combined_text = "\n\n".join([doc.text for doc in parsed_documents if doc.text])

        if not combined_text.strip():
            raise RuntimeError("LlamaParse returned empty text content.")

        return combined_text

    except Exception as e:
        st.error(f"Error in function 'parse_pdf_with_llama': {e}")
        raise  # re-raise so the caller can decide to fall back


def parse_pdf_fallback(file_bytes: bytes) -> str:
    """
    Fallback PDF text extraction using pdfplumber first, then PyPDF2.
    Used when LlamaParse is unavailable, unauthenticated, or fails.
    """
    extracted_text = ""

    # --- Attempt 1: pdfplumber ---
    try:
        if pdfplumber is not None:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                pages_text = [page.extract_text() or "" for page in pdf.pages]
                extracted_text = "\n\n".join(pages_text).strip()
            if extracted_text:
                return extracted_text
    except Exception as e:
        st.error(f"Error in function 'parse_pdf_fallback' (pdfplumber stage): {e}")

    # --- Attempt 2: PyPDF2 ---
    try:
        if PyPDF2 is not None:
            reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            pages_text = [page.extract_text() or "" for page in reader.pages]
            extracted_text = "\n\n".join(pages_text).strip()
            if extracted_text:
                return extracted_text
    except Exception as e:
        st.error(f"Error in function 'parse_pdf_fallback' (PyPDF2 stage): {e}")

    if not extracted_text:
        st.error("Error in function 'parse_pdf_fallback': No text could be extracted "
                  "by either pdfplumber or PyPDF2.")
    return extracted_text


def parse_pdf_document(file_bytes: bytes, filename: str, llama_key: str) -> str:
    """
    Orchestrates PDF parsing: tries LlamaParse first (if a key is present),
    and transparently falls back to local extraction on any failure.
    """
    try:
        if llama_key:
            try:
                st.info(f"Attempting LlamaParse parsing for '{filename}'...")
                return parse_pdf_with_llama(file_bytes, filename, llama_key)
            except Exception:
                st.warning(f"LlamaParse failed for '{filename}'. Falling back to local extraction.")
                return parse_pdf_fallback(file_bytes)
        else:
            st.info("LLAMA_PARSE_KEY not provided. Using local PDF extraction fallback.")
            return parse_pdf_fallback(file_bytes)
    except Exception as e:
        st.error(f"Error in function 'parse_pdf_document': {e}")
        return ""


def parse_json_data(raw_text: str) -> str:
    """
    Validates and flattens raw JSON text into a plain-text representation
    suitable for chunking. Raises a clear error on invalid JSON.
    """
    try:
        parsed_obj = json.loads(raw_text)
        # Pretty-print so structure/keys remain human & LLM readable.
        return json.dumps(parsed_obj, indent=2, ensure_ascii=False)
    except json.JSONDecodeError as e:
        st.error(f"Error in function 'parse_json_data': Invalid JSON - {e}")
        return ""
    except Exception as e:
        st.error(f"Error in function 'parse_json_data': {e}")
        return ""


def parse_markdown_data(raw_text: str) -> str:
    """
    Directly ingests Markdown content. No heavy parsing is required, but we
    still validate that the content is non-empty text.
    """
    try:
        if not isinstance(raw_text, str):
            raise ValueError("Markdown content must be a string.")
        if not raw_text.strip():
            raise ValueError("Markdown content is empty.")
        return raw_text
    except Exception as e:
        st.error(f"Error in function 'parse_markdown_data': {e}")
        return ""


# ==============================================================================
# BLOCK 5: CHUNKING LOGIC
# ==============================================================================
def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE,
               chunk_overlap: int = DEFAULT_CHUNK_OVERLAP) -> list:
    """
    A dependency-free 'recursive character text splitter'.
    Attempts to split on the largest semantic boundary first
    (paragraph -> line -> space -> character) while respecting
    chunk_size, and stitches overlap between consecutive chunks.
    """
    try:
        if not text or not text.strip():
            raise ValueError("Cannot chunk empty text.")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

        separators = ["\n\n", "\n", ". ", " ", ""]

        def _split(segment: str, seps: list) -> list:
            # Base case: segment already fits.
            if len(segment) <= chunk_size:
                return [segment]

            if not seps:
                # No more separators to try -> hard-split by character.
                return [segment[i:i + chunk_size] for i in range(0, len(segment), chunk_size)]

            sep = seps[0]
            parts = segment.split(sep) if sep else list(segment)

            # Re-assemble parts into pieces close to chunk_size.
            pieces, current = [], ""
            for part in parts:
                candidate = current + (sep if current else "") + part
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        pieces.append(current)
                    # If a single part is still too big, recurse with next separator.
                    if len(part) > chunk_size:
                        pieces.extend(_split(part, seps[1:]))
                        current = ""
                    else:
                        current = part
            if current:
                pieces.append(current)
            return pieces

        raw_pieces = _split(text, separators)

        # Apply overlap by prepending the tail of the previous chunk.
        overlapped_chunks = []
        for i, piece in enumerate(raw_pieces):
            if i == 0 or chunk_overlap == 0:
                overlapped_chunks.append(piece)
            else:
                prev_tail = raw_pieces[i - 1][-chunk_overlap:]
                overlapped_chunks.append(prev_tail + piece)

        # Filter out any empty/whitespace-only chunks.
        final_chunks = [c.strip() for c in overlapped_chunks if c.strip()]
        return final_chunks

    except Exception as e:
        st.error(f"Error in function 'chunk_text': {e}")
        return []


# ==============================================================================
# BLOCK 6: STORAGE FUNCTIONS
# ==============================================================================
def save_chunks_to_db(user_id: int, source_name: str, file_type: str, chunks: list) -> int:
    """
    Persists a list of text chunks into the 'documents' table.
    Returns the number of chunks successfully saved.
    """
    try:
        if not chunks:
            raise ValueError("No chunks provided to save.")

        conn = get_db_connection()
        cursor = conn.cursor()
        timestamp = datetime.utcnow().isoformat()

        records = [(user_id, source_name, file_type, chunk, timestamp) for chunk in chunks]
        cursor.executemany(
            """INSERT INTO documents (user_id, source_name, file_type, chunk_content, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            records,
        )
        conn.commit()
        saved_count = cursor.rowcount if cursor.rowcount != -1 else len(records)
        conn.close()
        return saved_count
    except Exception as e:
        st.error(f"Error in function 'save_chunks_to_db': {e}")
        return 0


def fetch_all_chunks(user_id: int) -> pd.DataFrame:
    """
    Retrieves every chunk belonging to a given user as a pandas DataFrame,
    for display in the Chunk Inspector tab.
    """
    try:
        conn = get_db_connection()
        df = pd.read_sql_query(
            """SELECT id, source_name, file_type, chunk_content, created_at
               FROM documents WHERE user_id = ? ORDER BY id DESC""",
            conn,
            params=(user_id,),
        )
        conn.close()
        return df
    except Exception as e:
        st.error(f"Error in function 'fetch_all_chunks': {e}")
        return pd.DataFrame()


def delete_all_chunks(user_id: int) -> bool:
    """
    Deletes all chunks belonging to a user (utility for resetting the KB).
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM documents WHERE user_id = ?", (user_id,))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        st.error(f"Error in function 'delete_all_chunks': {e}")
        return False


# ==============================================================================
# BLOCK 7: RETRIEVAL LOGIC (TF-IDF, ZERO EXTERNAL VECTOR DB DEPENDENCY)
# ==============================================================================
def retrieve_context(query: str, user_id: int, top_k: int = TOP_K_RETRIEVAL) -> list:
    """
    Performs TF-IDF vectorization + cosine similarity over all chunks stored
    for the current user, and returns the top_k most relevant chunks.
    Each result is a dict: {id, source_name, file_type, chunk_content, score}
    """
    try:
        df = fetch_all_chunks(user_id)
        if df.empty:
            raise ValueError("No document chunks found in the database for this user. "
                              "Please ingest documents first.")

        corpus = df["chunk_content"].tolist()

        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(corpus + [query])

        query_vector = tfidf_matrix[-1]
        chunk_vectors = tfidf_matrix[:-1]

        similarities = cosine_similarity(query_vector, chunk_vectors).flatten()
        df["score"] = similarities

        top_results = df.sort_values("score", ascending=False).head(top_k)

        results = []
        for _, row in top_results.iterrows():
            results.append({
                "id": row["id"],
                "source_name": row["source_name"],
                "file_type": row["file_type"],
                "chunk_content": row["chunk_content"],
                "score": round(float(row["score"]), 4),
            })
        return results

    except Exception as e:
        st.error(f"Error in function 'retrieve_context': {e}")
        return []


# ==============================================================================
# BLOCK 8: LLM GENERATION (GROQ CLOUD)
# ==============================================================================
def query_groq_llm(question: str, context_chunks: list, groq_key: str) -> str:
    """
    Sends the retrieved context + user question to the Groq-hosted LLM and
    returns the generated answer text.
    """
    try:
        if not GROQ_AVAILABLE:
            raise RuntimeError("The 'groq' package is not installed.")
        if not groq_key:
            raise RuntimeError("GROQ_API_KEY is missing.")
        if not context_chunks:
            raise RuntimeError("No context chunks were supplied for grounding the answer.")

        context_text = "\n\n---\n\n".join(
            [f"[Source: {c['source_name']}]\n{c['chunk_content']}" for c in context_chunks]
        )

        system_prompt = (
            "You are a precise, factual Retrieval-Augmented Generation assistant. "
            "Answer the user's question using ONLY the information in the provided "
            "context. If the context does not contain the answer, clearly state that "
            "the information is not available in the knowledge base. Cite the source "
            "name(s) you used when possible. Be concise and accurate."
        )

        user_prompt = f"CONTEXT:\n{context_text}\n\nQUESTION:\n{question}"

        client = Groq(api_key=groq_key)
        completion = client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=1024,
        )

        answer = completion.choices[0].message.content
        if not answer:
            raise RuntimeError("Groq API returned an empty response.")
        return answer

    except Exception as e:
        st.error(f"Error in function 'query_groq_llm': {e}")
        return ""


# ==============================================================================
# BLOCK 9: INGESTION ORCHESTRATOR
# ==============================================================================
def process_and_store_document(raw_text: str, source_name: str, file_type: str,
                                user_id: int, chunk_size: int, chunk_overlap: int) -> int:
    """
    High-level orchestrator: chunks the given raw_text and persists the
    resulting chunks to the database. Returns number of chunks stored.
    """
    try:
        if not raw_text or not raw_text.strip():
            raise ValueError(f"No parseable text extracted from '{source_name}'.")

        chunks = chunk_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            raise ValueError(f"Chunking produced zero chunks for '{source_name}'.")

        saved = save_chunks_to_db(user_id, source_name, file_type, chunks)
        return saved
    except Exception as e:
        st.error(f"Error in function 'process_and_store_document': {e}")
        return 0


# ==============================================================================
# BLOCK 10: STREAMLIT UI - CONFIGURATION SIDEBAR (API KEYS)
# ==============================================================================
def get_api_keys() -> dict:
    """
    Retrieves GROQ_API_KEY and LLAMA_PARSE_KEY silently from the environment.
    Resolution order:
      1. Variables loaded from a local '.env' file (via python-dotenv), which
         populates os.environ at import time.
      2. Variables already present in the OS environment (e.g. set by the
         deployment platform / container / CI secrets).
      3. Streamlit Secrets (st.secrets), as a final fallback for platforms
         like Streamlit Community Cloud that don't support .env files.

    IMPORTANT: The end user is NEVER prompted for these keys — there is no
    sidebar input. If a key is missing, functions that need it (LlamaParse,
    Groq) will raise a clear, specific error at the point of use.
    """
    try:
        groq_key = os.environ.get("GROQ_API_KEY", "")
        llama_key = os.environ.get("LLAMA_PARSE_KEY", "")

        # Fallback to Streamlit Secrets if not found in the environment.
        if not groq_key or not llama_key:
            try:
                if not groq_key:
                    groq_key = st.secrets.get("GROQ_API_KEY", "")
                if not llama_key:
                    llama_key = st.secrets.get("LLAMA_PARSE_KEY", "")
            except Exception:
                # st.secrets may not exist locally (no secrets.toml) - that's fine.
                pass

        # Surface a one-time, non-blocking notice in the sidebar so the user
        # (or the developer debugging deployment) knows the key status,
        # without ever asking them to type a key in.
        with st.sidebar:
            st.markdown("### 🔑 API Key Status")
            st.write("GROQ_API_KEY:", "✅ Loaded" if groq_key else "❌ Missing")
            st.write("LLAMA_PARSE_KEY:", "✅ Loaded" if llama_key else "⚠️ Missing (PDF fallback will be used)")
            if not DOTENV_AVAILABLE:
                st.caption("Note: 'python-dotenv' is not installed, so .env files are not being read "
                           "automatically. Install it or set the variables in your OS/host environment.")

        if not groq_key:
            st.error("Error in function 'get_api_keys': GROQ_API_KEY was not found in the .env file, "
                      "environment variables, or Streamlit Secrets. The QA/chat feature will not work "
                      "until it is set.")

        return {"groq_key": groq_key, "llama_key": llama_key}
    except Exception as e:
        st.error(f"Error in function 'get_api_keys': {e}")
        return {"groq_key": "", "llama_key": ""}


# ==============================================================================
# BLOCK 11: STREAMLIT UI - LOGIN / SIGNUP PAGE
# ==============================================================================
def render_login_page():
    """
    Renders the authentication gate. Blocks access to the main app until a
    user successfully logs in. Also offers a signup form for new users.
    """
    st.title("📚 RAG Pipeline — Secure Login")
    st.caption("SQLite-backed authentication • Please log in or sign up to continue.")

    login_tab, signup_tab = st.tabs(["🔐 Login", "🆕 Sign Up"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Login")

        if submitted:
            try:
                user = authenticate_user(username, password)
                if user:
                    st.session_state["logged_in"] = True
                    st.session_state["user_id"] = user["id"]
                    st.session_state["username"] = user["username"]
                    st.success(f"Welcome back, {user['username']}!")
                    st.rerun()
            except Exception as e:
                st.error(f"Error in function 'render_login_page' (login stage): {e}")

    with signup_tab:
        with st.form("signup_form"):
            new_username = st.text_input("Choose a Username", key="signup_username")
            new_password = st.text_input("Choose a Password", type="password", key="signup_password")
            confirm_password = st.text_input("Confirm Password", type="password", key="signup_confirm")
            signup_submitted = st.form_submit_button("Create Account")

        if signup_submitted:
            try:
                if new_password != confirm_password:
                    st.error("Error in function 'render_login_page' (signup stage): Passwords do not match.")
                elif len(new_password) < 6:
                    st.error("Error in function 'render_login_page' (signup stage): "
                              "Password must be at least 6 characters long.")
                else:
                    created = create_user(new_username, new_password)
                    if created:
                        st.success("Account created successfully! Please log in via the Login tab.")
            except Exception as e:
                st.error(f"Error in function 'render_login_page' (signup stage): {e}")


# ==============================================================================
# BLOCK 12: STREAMLIT UI - DATA INGESTION TAB
# ==============================================================================
def render_ingestion_tab(api_keys: dict):
    """
    Renders the Data Ingestion UI supporting JSON, Markdown, and PDF sources.
    """
    st.subheader("📥 Data Ingestion")

    col1, col2 = st.columns(2)
    with col1:
        chunk_size = st.number_input("Chunk Size", min_value=100, max_value=5000,
                                      value=DEFAULT_CHUNK_SIZE, step=50)
    with col2:
        chunk_overlap = st.number_input("Chunk Overlap", min_value=0, max_value=1000,
                                         value=DEFAULT_CHUNK_OVERLAP, step=10)

    json_tab, md_tab, pdf_tab = st.tabs(["🧾 JSON", "📝 Markdown", "📄 PDF"])

    # --- JSON INGESTION ---
    with json_tab:
        json_text_input = st.text_area("Paste JSON content", height=200, key="json_text_area")
        json_file = st.file_uploader("...or upload a .json file", type=["json"], key="json_uploader")
        json_source_name = st.text_input("Source name for this JSON data", value="pasted_json.json")

        if st.button("Process JSON", key="process_json_btn"):
            try:
                raw_content = ""
                if json_file is not None:
                    raw_content = json_file.read().decode("utf-8")
                    json_source_name = json_file.name
                elif json_text_input.strip():
                    raw_content = json_text_input
                else:
                    raise ValueError("Please provide JSON via text area or file upload.")

                parsed_text = parse_json_data(raw_content)
                if parsed_text:
                    saved = process_and_store_document(
                        parsed_text, json_source_name, "json",
                        st.session_state["user_id"], chunk_size, chunk_overlap,
                    )
                    if saved:
                        st.success(f"✅ Stored {saved} chunks from '{json_source_name}'.")
            except Exception as e:
                st.error(f"Error in function 'render_ingestion_tab' (JSON stage): {e}")

    # --- MARKDOWN INGESTION ---
    with md_tab:
        md_text_input = st.text_area("Paste Markdown content", height=200, key="md_text_area")
        md_file = st.file_uploader("...or upload a .md file", type=["md", "markdown"], key="md_uploader")
        md_source_name = st.text_input("Source name for this Markdown data", value="pasted_notes.md")

        if st.button("Process Markdown", key="process_md_btn"):
            try:
                raw_content = ""
                if md_file is not None:
                    raw_content = md_file.read().decode("utf-8")
                    md_source_name = md_file.name
                elif md_text_input.strip():
                    raw_content = md_text_input
                else:
                    raise ValueError("Please provide Markdown via text area or file upload.")

                parsed_text = parse_markdown_data(raw_content)
                if parsed_text:
                    saved = process_and_store_document(
                        parsed_text, md_source_name, "markdown",
                        st.session_state["user_id"], chunk_size, chunk_overlap,
                    )
                    if saved:
                        st.success(f"✅ Stored {saved} chunks from '{md_source_name}'.")
            except Exception as e:
                st.error(f"Error in function 'render_ingestion_tab' (Markdown stage): {e}")

    # --- PDF INGESTION ---
    with pdf_tab:
        pdf_file = st.file_uploader("Upload a PDF file", type=["pdf"], key="pdf_uploader")

        if st.button("Process PDF", key="process_pdf_btn"):
            try:
                if pdf_file is None:
                    raise ValueError("Please upload a PDF file first.")

                pdf_bytes = pdf_file.read()
                parsed_text = parse_pdf_document(pdf_bytes, pdf_file.name, api_keys.get("llama_key", ""))

                if parsed_text:
                    saved = process_and_store_document(
                        parsed_text, pdf_file.name, "pdf",
                        st.session_state["user_id"], chunk_size, chunk_overlap,
                    )
                    if saved:
                        st.success(f"✅ Stored {saved} chunks from '{pdf_file.name}'.")
            except Exception as e:
                st.error(f"Error in function 'render_ingestion_tab' (PDF stage): {e}")


# ==============================================================================
# BLOCK 13: STREAMLIT UI - DATABASE CHUNK INSPECTOR TAB
# ==============================================================================
def render_inspector_tab():
    """
    Displays every chunk stored for the current user, with both a compact
    DataFrame view and expandable per-chunk detail views.
    """
    st.subheader("🔍 Database Chunk Inspector")
    st.caption("Verify exactly how your documents were parsed and chunked before retrieval.")

    try:
        df = fetch_all_chunks(st.session_state["user_id"])

        if df.empty:
            st.info("No chunks found yet. Ingest a document in the 'Data Ingestion' tab first.")
            return

        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.metric("Total Chunks Stored", len(df))
        with col_b:
            if st.button("🗑️ Clear My Knowledge Base"):
                if delete_all_chunks(st.session_state["user_id"]):
                    st.success("All chunks deleted.")
                    st.rerun()

        st.markdown("#### Tabular View")
        display_df = df.copy()
        display_df["chunk_content_preview"] = display_df["chunk_content"].str.slice(0, 120) + "..."
        st.dataframe(
            display_df[["id", "source_name", "file_type", "chunk_content_preview", "created_at"]],
            use_container_width=True,
        )

        st.markdown("#### Expandable Full-Text View")
        for _, row in df.iterrows():
            with st.expander(f"Chunk #{row['id']} — {row['source_name']} ({row['file_type']})"):
                st.text(row["chunk_content"])

    except Exception as e:
        st.error(f"Error in function 'render_inspector_tab': {e}")


# ==============================================================================
# BLOCK 14: STREAMLIT UI - QUESTION ANSWERING (CHAT) TAB
# ==============================================================================
def render_qa_tab(api_keys: dict):
    """
    Renders the conversational RAG QA interface:
      1. User asks a question.
      2. Top-K chunks are retrieved via TF-IDF and displayed for transparency.
      3. Groq LLM generates a grounded answer using those chunks as context.
    """
    st.subheader("💬 Ask Your Knowledge Base")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Render prior conversation turns.
    for turn in st.session_state["chat_history"]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    user_question = st.chat_input("Ask a question about your ingested documents...")

    if user_question:
        st.session_state["chat_history"].append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        try:
            with st.spinner("Retrieving relevant chunks..."):
                retrieved = retrieve_context(user_question, st.session_state["user_id"], TOP_K_RETRIEVAL)

            if retrieved:
                with st.expander(f"🔎 Top {len(retrieved)} Retrieved Chunks (used as context)", expanded=True):
                    for rank, chunk in enumerate(retrieved, start=1):
                        st.markdown(
                            f"**#{rank} | Source:** `{chunk['source_name']}` "
                            f"| **Relevance Score:** `{chunk['score']}`"
                        )
                        st.code(chunk["chunk_content"], language="markdown")

                with st.spinner("Generating answer with Groq..."):
                    answer = query_groq_llm(user_question, retrieved, api_keys.get("groq_key", ""))

                if answer:
                    st.session_state["chat_history"].append({"role": "assistant", "content": answer})
                    with st.chat_message("assistant"):
                        st.markdown(answer)
            else:
                st.warning("No relevant context could be retrieved for this question.")

        except Exception as e:
            st.error(f"Error in function 'render_qa_tab': {e}")


# ==============================================================================
# BLOCK 15: MAIN APPLICATION ENTRY POINT
# ==============================================================================
def main():
    """
    Application entry point. Initializes the database, gates access behind
    login, and renders the main tabbed RAG interface once authenticated.
    """
    try:
        init_db()

        if "logged_in" not in st.session_state:
            st.session_state["logged_in"] = False

        if not st.session_state["logged_in"]:
            render_login_page()
            return

        # --- Authenticated app shell ---
        st.title("📚 RAG Pipeline: SQLite + LlamaParse + Groq")
        st.caption(f"Logged in as **{st.session_state.get('username', 'unknown')}**")

        with st.sidebar:
            st.markdown(f"👤 **{st.session_state.get('username', '')}**")
            if st.button("Logout"):
                for key in ["logged_in", "user_id", "username", "chat_history"]:
                    st.session_state.pop(key, None)
                st.rerun()

        api_keys = get_api_keys()

        tab_ingest, tab_inspect, tab_qa = st.tabs(
            ["📥 Data Ingestion", "🔍 Database Chunk Inspector", "💬 Question Answering"]
        )

        with tab_ingest:
            render_ingestion_tab(api_keys)

        with tab_inspect:
            render_inspector_tab()

        with tab_qa:
            render_qa_tab(api_keys)

    except Exception as e:
        st.error(f"Error in function 'main': {e}")
        st.code(traceback.format_exc())


# ==============================================================================
# BLOCK 16: SCRIPT EXECUTION GUARD
# ==============================================================================
if __name__ == "__main__":
    main()