from langchain_community.chat_models import ChatTongyi
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders.web_base import WebBaseLoader
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

from dotenv import dotenv_values, load_dotenv
from pydantic import SecretStr

_DOTENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path=_DOTENV_PATH, override=False)

_llm = None
_embeddings = None


def _mask_secret(value: str | None):
    if not value:
        return None
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def dashscope_key_status():
    dotenv_value = dotenv_values(_DOTENV_PATH).get("DASHSCOPE_API_KEY")
    env_value = os.getenv("DASHSCOPE_API_KEY")

    return {
        "dotenv_path": _DOTENV_PATH,
        "dotenv_has_key": bool(dotenv_value),
        "dotenv_masked": _mask_secret(dotenv_value),
        "env_has_key": bool(env_value),
        "env_masked": _mask_secret(env_value),
        "env_equals_dotenv": (dotenv_value == env_value) if (dotenv_value and env_value) else None,
        "using_env_value": bool(env_value),
    }


def _get_llm():
    global _llm
    if _llm is None:
        provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
        if provider == "deepseek":
            api_key = os.getenv("DEEPSEEK_API_KEY")
            if not api_key:
                raise ValueError("未设置环境变量 DEEPSEEK_API_KEY（DeepSeek API Key）")
            base_url = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")
            model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
            _llm = ChatOpenAI(api_key=SecretStr(api_key), base_url=base_url, model=model)
        else:
            api_key = os.getenv("DASHSCOPE_API_KEY")
            if not api_key:
                raise ValueError("未设置环境变量 DASHSCOPE_API_KEY（通义千问 / DashScope API Key）")
            model = os.getenv("TONGYI_MODEL", "qwen-plus")
            _llm = ChatTongyi(model=model, api_key=SecretStr(api_key))
    return _llm


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("未设置环境变量 DASHSCOPE_API_KEY（通义千问 / DashScope API Key）")
        model = os.getenv("TONGYI_EMBEDDING_MODEL", "text-embedding-v1")
        _embeddings = DashScopeEmbeddings(model=model, dashscope_api_key=api_key)
    return _embeddings


def _invoke_llm(prompt: str):
    try:
        return _get_llm().invoke(prompt)
    except ValueError as e:
        msg = str(e)
        provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
        if provider == "deepseek":
            if "401" in msg or "invalid" in msg.lower() or "api key" in msg.lower():
                raise ValueError("DeepSeek API Key 无效或无权限：请更新 .env 中的 DEEPSEEK_API_KEY，并重启 Streamlit。") from e
        else:
            if "InvalidApiKey" in msg or "Invalid API-key" in msg or "status_code: 401" in msg:
                raise ValueError("DashScope API Key 无效或无权限：请更新 .env 中的 DASHSCOPE_API_KEY，并重启 Streamlit。") from e
        raise


def ask_gemini(prompt):
    """
    Sends a prompt to the chat model and returns the response content.

    Args:
        prompt (str): The prompt to send to the chat model.

    Returns:
        str: The response content from the chat model.
    """
    AI_Respose = _invoke_llm(prompt)
    return AI_Respose.content



def rag_with_url(target_url, prompt):
    """
    Retrieves relevant documents from a target URL and generates an AI response based on the prompt.

    Args:
        target_url (str): The URL of the target document.
        prompt (str): The prompt for generating the AI response.

    Returns:
        str: The generated AI response.

    Raises:
        Any exceptions that may occur during the execution of the function.

    """
    loader = WebBaseLoader(target_url)
    raw_document = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=0,
        length_function=len
    )

    splited_document = text_splitter.split_documents(raw_document)

    vector_store = FAISS.from_documents(splited_document, _get_embeddings())

    retriever = vector_store.as_retriever()

    relevant_documents = retriever.invoke(prompt)

    final_prompt = prompt + " " + " ".join([doc.page_content for doc in relevant_documents])

    AI_Respose = _invoke_llm(final_prompt)

    return AI_Respose.content



def rag_with_pdf(file_path, prompt):
    
    """
    Performs RAG (Retrieval-Augmented Generation) using a PDF file.

    Args:
        file_path (str): The path to the PDF file.
        prompt (str): The prompt for the RAG model.

    Returns:
        tuple: A tuple containing the AI response content and a list of relevant documents.

    Raises:
        Any specific exceptions that may occur during the execution of the function.

    """
    loader = PyPDFLoader(file_path)
    
    raw_document = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 0,
        length_function = len
    )

    splited_document = text_splitter.split_documents(raw_document)

    vector_store = FAISS.from_documents(splited_document, _get_embeddings())

    retriever = vector_store.as_retriever()

    relevant_documents = retriever.invoke(prompt)

    final_prompt = prompt + " " + " ".join([doc.page_content for doc in relevant_documents])

    AI_Respose = _invoke_llm(final_prompt)

    return AI_Respose.content, relevant_documents
