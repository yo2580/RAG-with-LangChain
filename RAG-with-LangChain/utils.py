import rag_config
import rag_loaders
import rag_models
import rag_pipeline


def dashscope_key_status():
    return rag_config.dashscope_key_status()


def ask_gemini(prompt):
    """
    Sends a prompt to the chat model and returns the response content.

    Args:
        prompt (str): The prompt to send to the chat model.

    Returns:
        str: The response content from the chat model.
    """
    AI_Respose = rag_models.invoke_chat(prompt)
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
    raw_document = rag_loaders.load_from_url(target_url)
    splited_document = rag_pipeline.split_documents(raw_document, chunk_size=1000, chunk_overlap=0)
    vector_store = rag_pipeline.build_vector_store(splited_document, rag_models.get_embeddings())
    relevant_documents = rag_pipeline.retrieve_relevant_documents(vector_store, prompt)
    final_prompt = rag_pipeline.build_final_prompt(prompt, relevant_documents)
    AI_Respose = rag_models.invoke_chat(final_prompt)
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
    raw_document = rag_loaders.load_from_pdf(file_path)
    splited_document = rag_pipeline.split_documents(raw_document, chunk_size=1000, chunk_overlap=0)
    vector_store = rag_pipeline.build_vector_store(splited_document, rag_models.get_embeddings())
    relevant_documents = rag_pipeline.retrieve_relevant_documents(vector_store, prompt)
    final_prompt = rag_pipeline.build_final_prompt(prompt, relevant_documents)
    AI_Respose = rag_models.invoke_chat(final_prompt)
    return AI_Respose.content, relevant_documents
