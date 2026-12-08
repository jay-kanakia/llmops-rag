from fastapi import APIRouter,status,HTTPException
from src.api.schemas import AppHealthResponse,DependencyHealthResponse
from langchain_ollama import ChatOllama
from src.app.clients import llm
from src.app.vector_store import get_retriever

llm = ChatOllama(model='gemma4:31b-cloud')

router = APIRouter(prefix="/health",tags=["health"])

@router.get("",response_model=AppHealthResponse)
def application_health()->AppHealthResponse:
    return AppHealthResponse(message="Welcome to the Chatbot")

@router.get('/dependencies',response_model=DependencyHealthResponse)
def dependency_health()->DependencyHealthResponse:
    llm_health : str = 'healthy'
    llm_error : str = None
    try:
        llm.invoke('hi')
    except Exception as e:
        llm_health = 'unhealthy'
        llm_error = str(e)

    retriever_health : str = 'healthy'
    retriever_error : str | None = None

    try:
        retriever = get_retriever()
        docs = retriever.invoke('What is context recall')
        if not docs:
            retriever_health  = 'unhealthy'
            retriever_error  = 'No documents retrieved'
    except Exception as e:
        retriever_health = 'unhealthy'
        retriever_error = str(e)


    return DependencyHealthResponse(
        llm_health=llm_health,
        llm_error=llm_error,
        retriever_health=retriever_health,
        retriever_error=retriever_error
    )



    
    