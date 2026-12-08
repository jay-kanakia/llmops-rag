from fastapi import APIRouter,Depends,status,HTTPException
from langchain_core.documents import Document
from src.app.rag_workflow import graph as plain_graph
#from src.app.rag_workflow_guardrail import graph as guardrail_graph
from src.app.clients import logger

from src.api.security import require_admin_key
from src.api.schemas import (
    SerializedDocument,
    DebugGuardrailedRAGStateResponse,
    DebugRAGStateResponse,
    ChatRequest
)

# Optional import: guardrails is excluded in the slim Docker image (--no-default-groups)
try:
    from src.app.rag_workflow_guardrail import graph as guardrail_graph
except ImportError:
    guardrail_graph = None

router = APIRouter(prefix="/internal/debug",tags=['debug'],dependencies=[Depends(require_admin_key)])

def _serialize_docs(docs:list[Document] | None)->list[SerializedDocument]:
    return [
        SerializedDocument(page_content=d.page_content,metadata=d.metadata) for d in (docs or [])
    ]

def _common_state(state:dict)->dict:
    # Pull the shared RAG-state keys out of whatever the graph produced.
    # Nodes that didn't run simply leave their keys absent -> None / [].

    prompt = state.get('prompt')

    return{
        "query": state.get("query", ""),
        "retrieved_docs": _serialize_docs(state.get("retrieved_docs")),
        "context": state.get("context"),
        "prompt": str(prompt) if prompt is not None else None,
        "response": state.get("response")
    }

@router.post("/rag",response_model=DebugRAGStateResponse)
def debug_rag(request:ChatRequest)->DebugRAGStateResponse:
    # Runs the plain retrieve -> augmentation -> generation graph (no guardrails)
    # and returns its complete final state as a validated, non-streamed payload.
    try:
        result = plain_graph.invoke({'query':request.query})
    except Exception as e:
        logger.error(f"[debug plain graph invocation failed: {e}]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to run the RAG graph"
        ) from e 
    return DebugRAGStateResponse(**_common_state(state=result))

@router.post("/rag_with_guardrails", response_model=DebugGuardrailedRAGStateResponse)
def debug_rag_with_guardrails(request: ChatRequest) -> DebugGuardrailedRAGStateResponse:
    # Runs the guardrailed graph if installed; returns 501 in slim Docker builds.
    if guardrail_graph is None:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Guardrails are not installed in this container build.",
        )
    try:
        result = guardrail_graph.invoke({"query": request.query})
    except Exception as e:
        logger.error(f"[debug] guardrailed graph invocation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to run the guardrailed RAG graph",
        ) from e
    return DebugGuardrailedRAGStateResponse(
        **_common_state(state=result),
        guardrail_status=result.get("guardrail_status"),
        guardrail_stage=result.get("guardrail_stage"),
        guardrail_message=result.get("guardrail_message"),
    )