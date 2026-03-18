from langchain_community.vectorstores.faiss import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents, chunk_size: int = 1000, chunk_overlap: int = 0):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return text_splitter.split_documents(documents)


def build_vector_store(documents, embeddings):
    return FAISS.from_documents(documents, embeddings)


def retrieve_relevant_documents(vector_store, query: str, k: int | None = None):
    if k is None:
        retriever = vector_store.as_retriever()
    else:
        retriever = vector_store.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)


def _normalize_history(chat_history):
    if not chat_history:
        return []
    normalized = []
    for item in chat_history:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            role, content = item[0], item[1]
        else:
            continue
        if not role or not content:
            continue
        normalized.append({"role": str(role), "content": str(content)})
    return normalized


def _format_history(chat_history, max_messages: int = 12):
    history = _normalize_history(chat_history)
    if not history:
        return ""
    sliced = history[-max_messages:]
    lines = []
    for m in sliced:
        role = m["role"]
        content = m["content"]
        if role == "user":
            prefix = "用户"
        elif role == "assistant":
            prefix = "助手"
        else:
            prefix = role
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines).strip()


def build_final_prompt(query: str, relevant_documents, chat_history=None):
    context = " ".join([doc.page_content for doc in relevant_documents])
    history_text = _format_history(chat_history)
    if history_text:
        return (
            "你是一名严谨的助手，请结合对话历史与检索到的上下文回答。\n\n"
            f"对话历史:\n{history_text}\n\n"
            f"检索上下文:\n{context}\n\n"
            f"本轮问题:\n{query}\n"
        ).strip()
    return (
        "你是一名严谨的助手，请结合检索到的上下文回答。\n\n"
        f"检索上下文:\n{context}\n\n"
        f"本轮问题:\n{query}\n"
    ).strip()
