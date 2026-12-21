"""Factory do vector store: Supabase com pgvector (produção), Astra DB ou memória (offline)"""

import json
from collections.abc import Iterable
from functools import lru_cache
from typing import Any, Protocol, cast

import psycopg
from langchain_astradb import AstraDBVectorStore
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore, VectorStoreRetriever

from agentic_rag.config import get_settings
from agentic_rag.llm import get_embeddings

REPLACED_STATUS = "substituida"


class KnowledgeStore(Protocol):
    """O que a ingestão e o retriever precisam, igual em todos os bancos."""

    def add_documents(self, documents: list[Document], **kwargs: Any) -> list[str]: ...
    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool | None: ...
    def list_ids(self) -> set[str]: ...
    def delete_source(self, source: str) -> None: ...
    def current_filter(self) -> Any: ...
    def as_retriever(self, **kwargs: Any) -> VectorStoreRetriever: ...


def _literal(vector: list[float]) -> str:
    """Vetor no formato de texto do pgvector: [0.1,0.2,...]."""
    return "[" + ",".join(map(repr, vector)) + "]"


class PgVectorStore(VectorStore):
    """Chunks na tabela `vega_documents` do Supabase (veja supabase/migrations).

    SQL próprio em vez de um wrapper pronto porque o filtro de status precisa manter os
    documentos SEM status (PDFs): em SQL, `status <> 'substituida'` é nulo para eles e os
    descartaria em silêncio. Daí o IS DISTINCT FROM.
    """

    def __init__(self, url: str, embedding: Embeddings) -> None:
        self._url = url
        self._embedding = embedding

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    def _connect(self) -> psycopg.Connection:
        """Conexão curta, uma por operação (segura entre threads)."""
        # prepare_threshold=None: o pooler do Supabase não garante prepared statements
        return psycopg.connect(self._url, connect_timeout=10, prepare_threshold=None)

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        contents = list(texts)
        if ids is None or len(ids) != len(contents):
            raise ValueError("informe um id por texto")
        metas = metadatas or [{} for _ in contents]
        vectors = self._embedding.embed_documents(contents)
        rows = [
            (i, c, json.dumps(m, ensure_ascii=False, default=str), _literal(v))
            for i, c, m, v in zip(ids, contents, metas, vectors, strict=True)
        ]
        with self._connect() as conn, conn.cursor() as cursor:
            cursor.executemany(
                "insert into public.vega_documents (id, content, metadata, embedding) "
                "values (%s, %s, %s::jsonb, %s::extensions.vector) "
                "on conflict (id) do update set content = excluded.content, "
                "metadata = excluded.metadata, embedding = excluded.embedding",
                rows,
            )
        return ids

    def similarity_search(
        self, query: str, k: int = 4, filter: str | None = None, **kwargs: Any
    ) -> list[Document]:
        """Os k chunks mais próximos (cosseno), sem os que têm status igual a `filter`."""
        vector = _literal(self._embedding.embed_query(query))
        with self._connect() as conn:
            rows = conn.execute(
                "select id, content, metadata, "
                "1 - (embedding operator(extensions.<=>) %(v)s::extensions.vector) "
                "from public.vega_documents "
                "where metadata ->> 'status' is distinct from %(status)s "
                "order by embedding operator(extensions.<=>) %(v)s::extensions.vector "
                "limit %(k)s",
                {"v": vector, "status": filter or "", "k": k},
            ).fetchall()
        return [
            Document(id=i, page_content=c, metadata={**m, "score": round(float(s), 4)})
            for i, c, m, s in rows
        ]

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool:
        with self._connect() as conn:
            conn.execute("delete from public.vega_documents where id = any(%s)", (ids or [],))
        return True

    def list_ids(self) -> set[str]:
        with self._connect() as conn:
            return {r[0] for r in conn.execute("select id from public.vega_documents")}

    def delete_source(self, source: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "delete from public.vega_documents where metadata ->> 'source' = %s", (source,)
            )

    def current_filter(self) -> str:
        return REPLACED_STATUS

    @classmethod
    def from_texts(cls, *args: Any, **kwargs: Any) -> "PgVectorStore":
        raise NotImplementedError("use a ingestão (agentic_rag.ingestion.pipeline)")


class AstraStore(AstraDBVectorStore):
    """Astra DB, o banco vetorial das versões 1.x e 2.x."""

    def list_ids(self) -> set[str]:
        self.astra_env.ensure_db_setup()
        cursor = self.astra_env.collection.find({}, projection={"_id": True})
        return {str(doc["_id"]) for doc in cursor}

    def delete_source(self, source: str) -> None:
        self.delete_by_metadata_filter({"source": source})

    def current_filter(self) -> dict[str, dict[str, str]]:
        return {"status": {"$ne": REPLACED_STATUS}}


class LocalStore(InMemoryVectorStore):
    """Índice em memória do modo offline, montado a partir de data/raw no primeiro uso."""

    def list_ids(self) -> set[str]:
        return set(self.store)

    def delete_source(self, source: str) -> None:
        self.delete([i for i, d in self.store.items() if d["metadata"].get("source") == source])

    def current_filter(self) -> Any:
        return lambda doc: doc.metadata.get("status") != REPLACED_STATUS


@lru_cache  # O índice vive só na memória: precisa ser o mesmo objeto no processo todo
def _local_store() -> LocalStore:
    from agentic_rag.ingestion.loaders import load_documents
    from agentic_rag.ingestion.splitter import split_documents

    settings = get_settings()
    store = LocalStore(get_embeddings())
    documents = load_documents(settings.data_dir)
    store.add_documents(split_documents(documents, settings.chunk_size, settings.chunk_overlap))
    return store


def get_vector_store() -> KnowledgeStore:
    """Conecta ao vector store configurado (veja `Settings.resolved_vector_backend`)."""
    settings = get_settings()
    backend = settings.resolved_vector_backend
    if backend == "local":
        return cast(KnowledgeStore, _local_store())
    if backend == "pgvector":
        if settings.supabase_db_url is None:
            raise ValueError("defina SUPABASE_DB_URL no .env para usar o pgvector")
        return cast(
            KnowledgeStore,
            PgVectorStore(settings.supabase_db_url.get_secret_value(), get_embeddings()),
        )
    return cast(
        KnowledgeStore,
        AstraStore(
            collection_name=settings.astra_db_collection,
            embedding=get_embeddings(),
            api_endpoint=settings.astra_db_api_endpoint,
            token=settings.astra_db_application_token.get_secret_value(),
            metric="cosine",
        ),
    )
