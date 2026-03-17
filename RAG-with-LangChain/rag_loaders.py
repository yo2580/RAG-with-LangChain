from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_community.document_loaders.web_base import WebBaseLoader


def load_from_url(target_url: str):
    loader = WebBaseLoader(target_url)
    return loader.load()


def load_from_pdf(file_path: str):
    loader = PyPDFLoader(file_path)
    return loader.load()
