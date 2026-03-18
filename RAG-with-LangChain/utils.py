import rag_config
import rag_loaders
import rag_models
import rag_pipeline


def dashscope_key_status():
    return rag_config.dashscope_key_status()


def ask_gemini(prompt, chat_history=None):
    """
    Sends a prompt to the chat model and returns the response content.

    Args:
        prompt (str): The prompt to send to the chat model.

    Returns:
        str: The response content from the chat model.
    """
    final_prompt = rag_pipeline.build_final_prompt(prompt, [], chat_history=chat_history)
    AI_Respose = rag_models.invoke_chat(final_prompt)
    return AI_Respose.content


def chat_with_url(target_url, prompt, chat_history=None, k: int = 4):
    raw_document = rag_loaders.load_from_url(target_url)
    splited_document = rag_pipeline.split_documents(raw_document, chunk_size=1000, chunk_overlap=0)
    vector_store = rag_pipeline.build_vector_store(splited_document, rag_models.get_embeddings())
    relevant_documents = rag_pipeline.retrieve_relevant_documents(vector_store, prompt, k=k)
    final_prompt = rag_pipeline.build_final_prompt(prompt, relevant_documents, chat_history=chat_history)
    AI_Respose = rag_models.invoke_chat(final_prompt)
    return AI_Respose.content, relevant_documents


def chat_with_pdf(file_path, prompt, chat_history=None, k: int = 4):
    raw_document = rag_loaders.load_from_pdf(file_path)
    splited_document = rag_pipeline.split_documents(raw_document, chunk_size=1000, chunk_overlap=0)
    vector_store = rag_pipeline.build_vector_store(splited_document, rag_models.get_embeddings())
    relevant_documents = rag_pipeline.retrieve_relevant_documents(vector_store, prompt, k=k)
    final_prompt = rag_pipeline.build_final_prompt(prompt, relevant_documents, chat_history=chat_history)
    AI_Respose = rag_models.invoke_chat(final_prompt)
    return AI_Respose.content, relevant_documents


def rag_with_url(target_url, prompt, chat_history=None, return_docs: bool = False, k: int = 4):
    answer, docs = chat_with_url(target_url, prompt, chat_history=chat_history, k=k)
    if return_docs:
        return answer, docs
    return answer


def rag_with_pdf(file_path, prompt, chat_history=None, k: int = 4):
    return chat_with_pdf(file_path, prompt, chat_history=chat_history, k=k)

