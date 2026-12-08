"""Build-time vector-store construction (run inside docker/Dockerfile.api).

Imports only app.vector_store + utils.transcript_utils, so it needs OPENAI_API_KEY
but deliberately never imports the RAG graph / Langfuse. Cleans data/raw -> data/processed
and embeds every chunk into saved-embeddings/ using the models in params.yaml.
"""

from src.app.clients import ROOT_DIR
from app.vector_store import (
    PROCESSED_TRANSCRIPT_DIR,
    chunk_overlap,
    chunk_size,
    upsert_document,
)
from utils.transcripts_utils import clean_and_save_transcripts

clean_and_save_transcripts(ROOT_DIR/"data"/"raw", PROCESSED_TRANSCRIPT_DIR)
print("ingest:", upsert_document(chunk_size, chunk_overlap))