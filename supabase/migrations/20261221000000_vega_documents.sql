-- Vector store de produção do Vega (pgvector). Rode no SQL Editor do Supabase.
create extension if not exists vector with schema extensions;

create table if not exists public.vega_documents (
    id text primary key,                         -- hash do texto e dos metadados
    content text not null,
    metadata jsonb not null default '{}'::jsonb,
    embedding extensions.vector(1536) not null,  -- text-embedding-3-small
    created_at timestamptz not null default now()
);

create index if not exists vega_documents_embedding_idx
    on public.vega_documents using hnsw (embedding extensions.vector_cosine_ops);
create index if not exists vega_documents_source_idx
    on public.vega_documents ((metadata ->> 'source'));

-- Sem políticas para anon/authenticated: a API REST pública do Supabase não lê a tabela
alter table public.vega_documents enable row level security;
revoke all on public.vega_documents from anon, authenticated;

-- Opcional (recomendado): usuário só para a aplicação, com acesso apenas a esta tabela.
-- Troque a senha antes de rodar e use este usuário em SUPABASE_DB_URL.
-- create role vega_app with login password 'TROQUE_ESTA_SENHA';
-- grant usage on schema public, extensions to vega_app;
-- grant select, insert, update, delete on public.vega_documents to vega_app;
-- create policy vega_app_all on public.vega_documents
--     for all to vega_app using (true) with check (true);
