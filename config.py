import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────
GROQ_API_KEY   = os.getenv("GROQ_API_KEY", "")
GITHUB_TOKEN   = os.getenv("GITHUB_TOKEN", "")          # optional

# ── LLM ──────────────────────────────────────────────────
LLM_MODEL      = "openai/gpt-oss-120b"      # Groq's recommended tool-calling model
LLM_TEMP       = 0.2
MAX_TOKENS     = 2048

# ── Embeddings ────────────────────────────────────────────
EMBED_MODEL    = "all-MiniLM-L6-v2"                     # free, local, fast

# ── Paths ─────────────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
REPOS_DIR      = BASE_DIR / "repos"                     # cloned repos land here
CHROMA_DIR     = BASE_DIR / "chroma_db"                 # vector store on disk

REPOS_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)

# ── Chunking ──────────────────────────────────────────────
MAX_CHUNK_LINES  = 80     # max lines per chunk
CHUNK_OVERLAP    = 5      # lines of overlap between chunks
MAX_FILE_SIZE_KB = 500    # skip files larger than this

# ── Retrieval ─────────────────────────────────────────────
TOP_K          = 8        # number of chunks returned per query
BM25_WEIGHT    = 0.3      # weight for keyword score  (rest goes to vector)

# ── Extensions we parse / embed ───────────────────────────
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".java", ".go", ".rs", ".cpp", ".c",
    ".cs", ".rb", ".php", ".swift", ".kt",
    ".md", ".txt", ".yaml", ".yml", ".toml",
    ".json", ".env.example", ".sh",
}