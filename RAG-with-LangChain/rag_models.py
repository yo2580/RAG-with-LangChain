import os

import rag_config

from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_openai import ChatOpenAI
from pydantic import SecretStr


_chat_model = None
_embeddings = None


def get_llm_provider():
    return os.getenv("LLM_PROVIDER", "deepseek").lower()


def get_chat_model():
    global _chat_model
    if _chat_model is not None:
        return _chat_model

    provider = get_llm_provider()
    if provider == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("未设置环境变量 DEEPSEEK_API_KEY（DeepSeek API Key）")
        base_url = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        _chat_model = ChatOpenAI(api_key=SecretStr(api_key), base_url=base_url, model=model)
        return _chat_model

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise ValueError("未设置环境变量 DASHSCOPE_API_KEY（通义千问 / DashScope API Key）")
    model = os.getenv("TONGYI_MODEL", "qwen-plus")
    _chat_model = ChatTongyi(model=model, api_key=SecretStr(api_key))
    return _chat_model


def get_embeddings():
    global _embeddings
    if _embeddings is not None:
        return _embeddings

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise ValueError("未设置环境变量 DASHSCOPE_API_KEY（通义千问 / DashScope API Key）")
    model = os.getenv("TONGYI_EMBEDDING_MODEL", "text-embedding-v1")
    _embeddings = DashScopeEmbeddings(model=model, dashscope_api_key=api_key)
    return _embeddings


def invoke_chat(prompt: str):
    try:
        return get_chat_model().invoke(prompt)
    except ValueError as e:
        msg = str(e)
        provider = get_llm_provider()
        if provider == "deepseek":
            if "401" in msg or "invalid" in msg.lower() or "api key" in msg.lower():
                raise ValueError("DeepSeek API Key 无效或无权限：请更新 .env 中的 DEEPSEEK_API_KEY，并重启 Streamlit。") from e
        else:
            if "InvalidApiKey" in msg or "Invalid API-key" in msg or "status_code: 401" in msg:
                raise ValueError("DashScope API Key 无效或无权限：请更新 .env 中的 DASHSCOPE_API_KEY，并重启 Streamlit。") from e
        raise
