"""Settings read from the environment (and `.env`, if present)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

LISA_BASE_URL = os.getenv("LISA_BASE_URL", "https://chat-1.ki-awz.iisys.de/api")
LISA_API_KEY = os.getenv("LISA_API_KEY", "")
LISA_MODEL = os.getenv("LISA_MODEL", "lisa-code-101")
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")
COLLECTION = os.getenv("COLLECTION", "docs")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
WORKSPACE = Path("workspace").resolve()
