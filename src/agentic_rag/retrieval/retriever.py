"""Factory do retriever sobre as políticas e documentos internos da empresa"""

from langchain_core.vectorstores import VectorStoreRetriever

from agentic_rag.config import get_settings
from agentic_rag.retrieval.vectorstore import get_vector_store


def get_retriever() -> VectorStoreRetriever:
    """Cria o retriever por similaridade, ignorando políticas substituídas.

    Returns:
        Retriever que devolve os k chunks mais parecidos com a pergunta.
    """
    settings = get_settings()
    store = get_vector_store()
    # Exclui só o que está marcado como substituído; documentos sem "status" (PDFs) continuam
    return store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.retriever_k, "filter": store.current_filter()},
    )
