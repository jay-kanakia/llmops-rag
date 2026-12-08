from dotenv import load_dotenv
from pathlib import Path

from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_ollama import ChatOllama,OllamaEmbeddings
from langchain_community.document_loaders import DirectoryLoader,TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from langgraph.graph import START,END,StateGraph
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config.parameters_config import params_config

from langfuse import get_client

# Loading APIs
load_dotenv()

app_configs = params_config.rag_app

langfuse = get_client()
system_prompt = langfuse.get_prompt(
    name='rag_app_system_prompt',
    label = app_configs.prompt_label,
    type='text'
)

# defining paths
ROOT_DIR = Path(__file__).parent.parent.parent
PROCESSED_TRANSCRIPT_DIR = ROOT_DIR/"data"/"processed"
VECTOR_STORE_DIR = ROOT_DIR/"saved_embeddings"

# Selecting llm and embedder
llm = ChatOpenAI(model=app_configs.llm)
embedder = OpenAIEmbeddings(model=app_configs.embedder_model,dimensions=app_configs.embedder_dimensions)

#llm = ChatOllama(model='gpt-oss:120b-cloud')
#embedder = OllamaEmbeddings(model='nomic-embed-text:latest',dimensions=768)

chunk_size = app_configs.chunk_size
chunk_overlap = app_configs.chunk_overlap

# load and update the knowledge the database
def upsert_document(chunk_size:int,chunk_overlap:int):
    # Loading documents
    loader = DirectoryLoader(path=PROCESSED_TRANSCRIPT_DIR.as_posix(),
                            loader_cls=TextLoader,
                            show_progress=True)
    documents = loader.load()

    # Splitting documnets
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=chunk_size,chunk_overlap=chunk_overlap,encoding_name=app_configs.tokenizer_encoding)
    chunks = splitter.split_documents(documents=documents)

    # Cretaing vector-store and persisting the chunks-embeddings
    vector_store = Chroma.from_documents(collection_name = app_configs.collection_name,
                                        documents=chunks,
                                        embedding=embedder,
                                        persist_directory=VECTOR_STORE_DIR.as_posix())

    return vector_store

def load_knowledge_base():
    # vector store
    vector_store = Chroma(collection_name = "rag_demo",
                                            embedding_function=embedder,
                                            persist_directory=VECTOR_STORE_DIR.as_posix())
    return vector_store

if VECTOR_STORE_DIR.exists():
    vector_store = load_knowledge_base()
else:
    vector_store = upsert_document(chunk_size=chunk_size,chunk_overlap=chunk_overlap)

# building retriever
retriever = vector_store.as_retriever(search_type=app_configs.search_type,
                                      search_kwargs={'k':app_configs.k})

# Defining State

class RagState(TypedDict):

    query : str
    retrived_docs : list[Document]
    context : str
    prompt : ChatPromptTemplate
    response : str

def retrieve(state : RagState)->dict:

    query = state['query']
    retrived_docs = retriever.invoke(query)
    context = "\n".join([doc.page_content for doc in retrived_docs])

    return {'retrived_docs':retrived_docs,'context':context}

def augmentation(state:RagState)->dict:

    prompt = ChatPromptTemplate.from_messages([
        ('system',system_prompt.prompt),
        ('human',"context:{context}\n\nquery:{query}")
    ])

    return {'prompt' : prompt}

def generation(state:RagState)->dict:

    query = state['query']
    context = state['context']
    prompt = state['prompt']

    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({'query':query,'context':context})

    return {'response' : response}

# create the graph

graph_builder = StateGraph(RagState)

graph_builder.add_node('retrieve',retrieve)
graph_builder.add_node('augmentation',augmentation)
graph_builder.add_node('generation',generation)

graph_builder.add_edge(START,'retrieve')
graph_builder.add_edge('retrieve','augmentation')
graph_builder.add_edge('augmentation','generation')
graph_builder.add_edge('generation',END)

graph = graph_builder.compile()
