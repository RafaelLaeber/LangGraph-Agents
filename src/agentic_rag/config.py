"""Configuração da aplicação, lida de variáveis de ambiente e do arquivo .env"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações tipadas e validadas da aplicação"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Modo offline: LLM, embeddings, câmbio e vector store simulados, sem nenhuma chave
    vega_offline: bool = False

    # Segredos. A chave da OpenAI só é dispensada no modo offline
    openai_api_key: SecretStr = SecretStr("")
    supabase_db_url: SecretStr | None = None  # Postgres com pgvector (vector store de produção)
    astra_db_api_endpoint: str = ""
    astra_db_application_token: SecretStr = SecretStr("")

    # Modelos
    llm_model: str = "gpt-6-luna"
    embedding_model: str = "text-embedding-3-small"

    # Vector Store. "auto": pgvector se houver SUPABASE_DB_URL, senão Astra DB
    vector_backend: Literal["auto", "pgvector", "astra", "local"] = "auto"
    astra_db_collection: str = "documents"

    # Ingestão
    data_dir: Path = Path("data/raw")
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    upload_max_mb: int = Field(default=20, gt=0)  # tamanho máximo de um arquivo enviado

    # Retriever
    retriever_k: int = Field(default=5, gt=0)

    # Câmbio (AwesomeAPI, sem chave)
    exchange_api_url: str = "https://economia.awesomeapi.com.br/json/last"
    exchange_timeout: float = Field(default=10.0, gt=0)

    # Memória de longo prazo (SQLite local)
    memory_db_path: Path = Path("storage/memory.sqlite")
    memory_max_items: int = Field(default=50, gt=0)  # fatos por colaborador
    memory_max_chars: int = Field(default=200, gt=0)  # tamanho máximo de cada fato

    # Memória de curto prazo (checkpoints do LangGraph em SQLite, sobrevive a reinícios)
    checkpoints_db_path: Path = Path("storage/checkpoints.sqlite")

    # Resumo da memória de curto prazo: ao passar de summary_trigger_tokens tokens nas
    # mensagens da conversa, as antigas viram um resumo e ficam inteiras só as mais recentes,
    # até somar cerca de summary_keep_tokens. Medido em tokens (e não em mensagens) para o
    # resumo não rodar a cada turno com tools, que gera várias mensagens curtas.
    summary_trigger_tokens: int = Field(default=12_000, gt=0)
    summary_keep_tokens: int = Field(default=4_000, gt=0)

    # Sistema multiagente: watchdog das chamadas a agentes especializados
    agent_timeout: float = Field(default=45.0, gt=0)  # segundos na 1ª tentativa
    agent_max_attempts: int = Field(default=3, gt=0)
    agent_timeout_growth: float = Field(default=1.5, ge=1)  # cada estouro dá mais prazo
    # Injeção de falha para testes e demonstração, ex.: "pesquisador:timeout" (1ª tentativa)
    vega_chaos: str = ""

    # Verificação cruzada: aprovação mínima no consenso ponderado e revisões por turno
    consensus_threshold: float = Field(default=0.7, gt=0, le=1)
    max_revisions: int = Field(default=2, ge=0)
    router_min_confidence: float = Field(default=0.6, ge=0, le=1)

    # Aprovação humana de reembolsos: acima do teto, só um diretor autoriza (política 2.0, §3)
    director_approval_brl: float = Field(default=800.0, gt=0)
    reimbursements_db_path: Path = Path("storage/reimbursements.sqlite")

    # Double-texting: o que fazer com mensagem nova enquanto a conversa ainda responde
    double_texting: Literal["reject", "enqueue"] = "reject"

    # Histórico de conversas (SQLite local)
    conversations_db_path: Path = Path("storage/conversations.sqlite")
    conversations_max_items: int = Field(default=30, gt=0)

    # Usuários e sessões (SQLite local). O cookie só deve ser Secure atrás de HTTPS.
    users_db_path: Path = Path("storage/users.sqlite")
    session_ttl_hours: int = Field(default=168, gt=0)  # validade do refresh token (sessão)
    session_cookie_secure: bool = False

    # JWT de acesso (HS256). Sem JWT_SECRET, uma chave aleatória é gerada e guardada em
    # jwt_secret_path na primeira execução (todas as instâncias precisam da mesma chave)
    jwt_secret: SecretStr | None = None
    jwt_secret_path: Path = Path("storage/jwt_secret.key")
    access_token_minutes: int = Field(default=15, gt=0)

    # Limite de tentativas de login: falhas dentro da janela bloqueiam novas tentativas
    # até a falha mais antiga sair dela. Por e-mail (força bruta numa conta) e por IP
    # (uma senha testada em vários e-mails)
    login_max_attempts: int = Field(default=5, gt=0)  # por e-mail
    login_max_attempts_per_ip: int = Field(default=20, gt=0)
    login_window_minutes: int = Field(default=15, gt=0)

    # LangSmith (opcional: sem chave, o tracing fica desligado)
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "vega-agent"

    @model_validator(mode="after")
    def _check_summary_limits(self) -> Self:
        if self.summary_keep_tokens >= self.summary_trigger_tokens:
            raise ValueError("summary_keep_tokens deve ser menor que summary_trigger_tokens")
        return self

    @model_validator(mode="after")
    def _check_credentials(self) -> Self:
        if not self.vega_offline and not self.openai_api_key.get_secret_value():
            raise ValueError("defina OPENAI_API_KEY no .env ou use VEGA_OFFLINE=true")
        return self

    @property
    def resolved_vector_backend(self) -> Literal["pgvector", "astra", "local"]:
        """Vector store em uso, já resolvido o "auto" e o modo offline."""
        if self.vega_offline:
            return "local"
        if self.vector_backend != "auto":
            return self.vector_backend
        has_supabase = self.supabase_db_url and self.supabase_db_url.get_secret_value()
        return "pgvector" if has_supabase else "astra"


@lru_cache  # Devolve o mesmo objeto sem precisar recriar
def get_settings() -> Settings:
    """Retorna a instância única de Settings, criada só na primeira chamada"""
    return Settings()


def setup_langsmith() -> bool:
    """Liga o tracing do LangSmith se houver chave no .env.

    O LangSmith lê a configuração de os.environ, e o pydantic-settings não
    exporta o .env para lá, então copiamos as variáveis manualmente.

    Returns:
        True se o tracing foi ligado.
    """
    settings = get_settings()
    # Chave ausente ou vazia ("LANGSMITH_API_KEY=" copiado do .env.example) = tracing desligado
    if settings.vega_offline:
        os.environ["LANGSMITH_TRACING"] = "false"
        return False
    if settings.langsmith_api_key is None or not settings.langsmith_api_key.get_secret_value():
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    return True
