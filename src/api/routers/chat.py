import time
import re
from collections.abc import Iterator
from pathlib import Path

from src.api.schemas import ChatRequest,UploadedFilesResponse
#from src.app.rag_workflow_guardrail import graph
from src.app.rag_workflow import graph
from src.app.clients import logger
from src.app.vector_store import vs,app_config

from fastapi import HTTPException,APIRouter,status
from fastapi.responses import StreamingResponse

def stream_reponse(text:str)->Iterator[str]:
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.02)

def natural_sort_key(filenames:str)->list[int | str]:

    parts = re.split(r"(\d+)",filenames)
    return [int(part) if part.isdigit() else part for part in parts]

router = APIRouter(prefix="/chat",tags=["chat"])


@router.post("")
def chat(request:ChatRequest)->StreamingResponse:
    # Input/retrieval/output guardrails run as nodes inside the graph
    # itself (see app/rag_workflow_with_guardrails.py). On a guardrail
    # failure, result["response"] is a fallback message set by
    # error_fallback_node/soft_fallback_node -- this route does not need
    # to branch on guardrail status. An exception here means something
    # outside the guardrail nodes broke (e.g. LLM/vector store call).

    try:
        result = graph.invoke({'query':request.query})
    except Exception as e:
        logger.error(f"[chat] graph invocation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process chat request"
        ) from e

    response_text = result["response"]
    return StreamingResponse(content=stream_reponse(response_text),media_type="text/plain")

@router.get("/files",response_model=UploadedFilesResponse)
def list_uploaded_files()->UploadedFilesResponse:

    try:
        records = vs.get(include=['metadatas'])
    except Exception as e:
        logger.error(f"[chat] failed to read vector store {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve uploaded files."
        ) from e
    filenames = sorted(
        {
            Path(meta['source']).name for meta in records['metadatas'] if meta and meta.get('source')
        },
        key=natural_sort_key
    )
    return UploadedFilesResponse(
        collection=app_config.collection_name,
        unique_files=len(filenames),
        filenames=filenames
    )