from fastapi import APIRouter, Depends, HTTPException, status

from src.app.clients import ROOT_DIR, logger
from src.app.vector_store import (
    PROCESSED_TRANSCRIPT_DIR,
    app_config,
    chunk_overlap,
    chunk_size,
    upsert_document,
    vs,
)
from utils.transcripts_utils import clean_and_save_transcripts

from src.api.schemas import ChunkCountResponse, TranscriptSyncResponse
from src.api.security import require_admin_key

router = APIRouter(
    prefix="/internal/vector-store",
    tags=["vector-store-admin"],
    dependencies=[Depends(require_admin_key)],
)

RAW_TRANSCRIPTS_DIR = ROOT_DIR/"data"/"raw"


@router.get("/chunks/count", response_model=ChunkCountResponse)
def count_chunks() -> ChunkCountResponse:
    # langchain_chroma.Chroma exposes no public count() wrapper; the
    # underlying chromadb Collection does, so we reach past the wrapper.
    try:
        count = vs._collection.count()
    except Exception as e:
        logger.error(f"[vector-store] failed to count chunks: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to count chunks in the vector store.",
        ) from e
    return ChunkCountResponse(collection=app_config.collection_name, count=count)


@router.post("/transcripts/sync", response_model=TranscriptSyncResponse)
def sync_transcripts() -> TranscriptSyncResponse:
    # The only place upsert_documents() gets called -- this endpoint is
    # the sole entry point for data-mutating ingestion. src/app/vector_store.py
    # never calls it on import, and neither does the RAG graph.
    try:
        clean_and_save_transcripts(RAW_TRANSCRIPTS_DIR, PROCESSED_TRANSCRIPT_DIR)
        stats = upsert_document(chunk_size, chunk_overlap)
    except Exception as e:
        logger.error(f"[vector-store] failed to sync transcripts: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to sync transcripts into the vector store.",
        ) from e
    return TranscriptSyncResponse(**stats)