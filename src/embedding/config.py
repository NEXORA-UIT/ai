"""Configuration constants for cloud Gemini embedding."""

DEFAULT_MODEL_ID: str = "gemini-embedding-001"
DEFAULT_MODEL_REVISION: str = "gemini-embedding-001:retrieval-v1"

# Dense embedding specifications
DEFAULT_DENSE_DIMENSION: int = 1024
DEFAULT_NORMALIZE_EMBEDDINGS: bool = True
DEFAULT_BATCH_SIZE: int = 8

# Numerical tolerance for L2 unit norm validation in float32
L2_NORM_TOLERANCE: float = 1e-4

# Cloud contract is separate until tokenizer and retrieval migrate in Tasks 2–3.
GEMINI_MODEL_ID = "gemini-embedding-001"
GEMINI_MODEL_REVISION = "gemini-embedding-001:retrieval-v1"
GEMINI_DEFAULT_BATCH_SIZE = 8
GEMINI_MAX_ATTEMPTS = 3
GEMINI_REQUEST_TIMEOUT_SECONDS = 15
GEMINI_BATCH_DEADLINE_SECONDS = 50
