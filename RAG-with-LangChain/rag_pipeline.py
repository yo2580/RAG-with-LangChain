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


def build_final_prompt(query: str, relevant_documents):
    context = " ".join([doc.page_content for doc in relevant_documents])
    return f"{query} {context}".strip()
