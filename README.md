# Assistente Vega: sistema multiagente com LangGraph

**Vega** é um assistente para os colaboradores de uma empresa. Um **supervisor** delega a agentes especializados: um consulta as políticas internas, outro faz câmbio e calcula reembolsos. Três verificadores conferem cada resposta antes do envio, e nenhum reembolso é registrado sem a decisão de uma pessoa.

O Vega não depende de uma empresa específica: ele responde com base nos documentos de `data/raw`. A base que acompanha o projeto é de exemplo, de uma empresa fictícia (Órbita Tecnologia). Para usar com outra empresa, troque os documentos e gere os embeddings de novo.

Projeto da disciplina **Arquiteturas Multiagentes com LangGraph** (pós-graduação Infnet), evolução do agente único da disciplina de LangChain. O [relatório técnico](entregaveis/rafael_portugal_ai-agents_langgraph-multiagent.pdf) explica as decisões, e o [vídeo](https://www.youtube.com/watch?v=Bbm8UzISBAI) mostra o sistema em execução. Usa **LangGraph 1.x**, **OpenAI**, **Supabase (PGVector)** e **LangSmith**, com API em **FastAPI**, interface em **React** e uma CLI.

**Sem chaves de API?** O [modo offline](#modo-offline-sem-chaves) roda o sistema inteiro com um modelo simulado.

## O que o agente faz

- **Responde sobre políticas e documentos internos** (reembolso, manual do colaborador, FAQ do Nimbus, relatórios financeiro de 2025 e de resultados de 2026), sempre buscando nos documentos e citando a fonte.
- **Converte despesas em moeda estrangeira** consultando uma API de câmbio real (AwesomeAPI). A conta é feita pela tool, com precisão decimal, e não pelo LLM.
- **Divide o trabalho entre agentes:** o roteador classifica o pedido e o supervisor delega ao pesquisador de políticas ou ao analista de despesas.
- **Confere antes de responder:** três verificadores votam na resposta. Se a pontuação fica abaixo de 0,70, o supervisor refaz; se não resolve, encaminha a uma pessoa.
- **Pede aprovação humana para reembolsos:** a execução para, mostra a proposta e só segue com aprovar, editar ou rejeitar. Despesa acima de R$ 800,00 exige um diretor.
- **Resiste a agentes travados:** um watchdog cancela a tarefa que passa do prazo e tenta de novo com prazo maior.
- **Lembra da conversa:** perguntas de acompanhamento ("e se fossem 30 euros?") usam o contexto dos turnos anteriores.
- **Resume conversas longas:** passado um limite de tokens, as mensagens mais antigas viram um resumo, o que economiza tokens.
- **Lembra do colaborador entre conversas:** guarda fatos sobre ele (nome, cidade, cargo) e os corrige ou apaga quando mudam, se repetem ou quando ele pede para esquecer.
- **Guarda o histórico:** as conversas ficam salvas, podem ser reabertas pela barra lateral e apagadas pelo ícone de lixeira.
- **Ignora políticas desatualizadas:** documentos marcados como `substituida` ficam fora da busca.
- **Não obedece a documentos:** todo conteúdo externo (documentos, API, memórias) é tratado como dado não confiável. Instruções embutidas nele são ignoradas (veja [Segurança](#segurança-prompt-injection)).
- **Guarda o próprio prompt e fica no assunto:** pedidos do prompt, de instruções internas, ferramentas ou modelo recebem uma recusa fixa, e assuntos fora da empresa recebem outra resposta fixa, sem alternativas. A única exceção é a apresentação: a perguntas como "quem é você?" ou "o que você faz?", o Vega se apresenta com um texto público fixo.
- **Recebe documentos novos pela interface:** a engrenagem (só para administradores) tem uma aba para adicionar arquivos, que são validados, salvos em `data/raw` e indexados.
- **Tem contas de usuário:** cada colaborador se registra e entra com e-mail e senha. Memórias, histórico e conversas ficam separados por conta, e o primeiro usuário registrado vira administrador. Na aba **Gerenciar usuários** da engrenagem, os administradores criam, editam (nome, e-mail, senha e papel) e apagam contas.

## Arquitetura

```
      React (/api, SSE)      CLI      LangGraph Platform (langgraph dev)
              └───────────────┴──────────────────┘
                              ▼
 proteger ──► preparar_contexto ──► rotear ──► supervisor ◄───────────────┐
 (recusa sem   (trimming, filtro,   (Agent       │  ▲                     │
  chamar LLM)   resumo)             Router)      │  │ AgentTool           │ revisar
                                                 ▼  │                     │ (até 2×)
                                               tools                      │
                 ┌───────────────┬───────────────┤                        │
                 ▼ A2A+watchdog  ▼ A2A+watchdog  ▼                        │
           pesquisador       analista      solicitar_reembolso            │
           (ReAct, RAG)      (ReAct,             │                        │
                 │            câmbio)            ▼                        │
                 └──► BLACKBOARD ◄──┘   aprovacao_humana (interrupt)      │
                          │                                               │
                          ▼  rascunho da resposta                         │
     verificador_fatos (0,45) │ auditor_fidelidade (0,35) │ conferente_valores (0,20)
                          └───────────► consenso ─────────────────────────┤
                                          │ aprovar (≥ 0,70)              
                                          ▼             escalar: encaminha a uma pessoa
                                      finalizar ──► resposta estruturada
```

| Mecanismo | Padrão | Onde |
|---|---|---|
| Classificar o pedido e limitar as ferramentas da rota | Agent Router | `hierarchical.py` (`rotear`) |
| Delegar a agentes expostos como ferramentas | Supervisor hierárquico, AgentTool | `hierarchical.py`, `agent_tool.py` |
| Evidência compartilhada entre agentes | Blackboard | `state.py` |
| Conferir e refazer a resposta | Reflexão e consenso ponderado | `verification.py` |
| Conferir se as instruções foram seguidas | Instruction Fidelity Auditing | `verification.py` (`auditor_fidelidade`) |
| Prazo, cancelamento e nova tentativa | Watchdog com retry adaptativo | `watchdog.py` |
| Troca de tarefas entre agentes | Protocolo A2A | `a2a.py`, `api/routers/a2a.py` |
| Pausar para uma pessoa decidir | Human-in-the-loop (`interrupt`/`Command`) | `reimbursement.py` |

**Memória compartilhada × privada:** o blackboard guarda o que cada agente apurou, com o resultado bruto das ferramentas, e continua entre os turnos. As mensagens internas de cada especialista são privadas e morrem com a tarefa.

As versões anteriores continuam no código para comparação: `react.py` (agente único), `plan_execute.py` e `supervisor.py` (supervisor simples).

**Indexação:** `data/raw/` → loaders (PDF, Markdown, TXT, com metadados do front matter YAML) → chunks (`RecursiveCharacterTextSplitter`) → embeddings (`text-embedding-3-small`, só dos chunks novos ou alterados) → PGVector (chunks que não existem mais são apagados).

**Vector store:** `VECTOR_BACKEND=auto` usa o Supabase se houver `SUPABASE_DB_URL`; senão o Astra DB, se configurado; senão um índice local em memória.

### Memória

| Camada | O que guarda | Onde |
|---|---|---|
| Curto prazo | Contexto do agente na conversa: mensagens, chamadas de tool e resumo das antigas | `storage/checkpoints.sqlite` (`SqliteSaver`), por `thread_id` |
| Longo prazo | Fatos sobre o colaborador | `storage/memory.sqlite` (`SqliteStore`), por `user_id` |
| Histórico | Todas as conversas e mensagens, para exibir e reabrir | `storage/conversations.sqlite`, por `user_id` |
| Reembolsos | Propostas decididas: valor proposto, valor decidido, quem decidiu e quando | `storage/reimbursements.sqlite`, por `user_id` |
| Contas | Usuários (senha com hash argon2) e sessões (só o hash do token) | `storage/users.sqlite` |

O `user_id` de todas as camadas é o `id` do usuário logado.

## Estrutura

```
src/agentic_rag/
├── config.py              # Settings (pydantic-settings) e setup do LangSmith
├── llm.py                 # chat model e embeddings (com trace no LangSmith)
├── ingestion/             # loaders, splitter, pipeline de indexação, upload e resumos para o trace
├── cli.py                 # conversa no terminal, mostrando agentes, votos e aprovação
├── offline.py             # modelo, embeddings e câmbio simulados (VEGA_OFFLINE)
├── multiagent/            # os grafos LangGraph
│   ├── hierarchical.py    # sistema atual: roteador, supervisor, verificação e aprovação
│   ├── react.py           # agente único (ToolNode + tools_condition)
│   ├── plan_execute.py    # alternativa Plan-and-Execute
│   ├── supervisor.py      # primeira versão do supervisor
│   ├── state.py           # estado, reducers, blackboard e saída estruturada
│   ├── history.py         # trimming, filtro e resumo do histórico
│   ├── specialists.py     # pesquisador e analista, com cartões A2A
│   ├── agent_tool.py      # agente exposto como ferramenta
│   ├── a2a.py             # tarefas e mensagens A2A
│   ├── watchdog.py        # prazo e retry adaptativo
│   ├── verification.py    # verificadores e consenso ponderado
│   ├── reimbursement.py   # proposta, interrupt e registro do reembolso
│   └── platform.py        # grafos para a LangGraph Platform
├── retrieval/
│   ├── vectorstore.py     # PGVector (Supabase), Astra DB ou índice local
│   └── retriever.py       # retriever com filtro de status
├── tools/
│   ├── rag_tool.py        # search_policies
│   ├── api_tool.py        # get_exchange_rate, convert_currency, calculate_reimbursement
│   └── memory_tool.py     # save_memory, update_memory, delete_memory
├── guardrails/            # proteção contra prompt injection
│   ├── untrusted.py       # envelope de dados externos (tag com sufixo aleatório)
│   ├── detection.py       # heurística de instruções embutidas
│   ├── memory.py          # validação dos fatos antes de gravar
│   ├── scope.py           # respostas fixas e detecção de pedidos de prompt
│   └── middleware.py      # envelope nos resultados de tool e bloqueio de pedidos de prompt
├── agent/
│   ├── prompts.py         # system prompt e prompt de resumo
│   └── agent.py           # get_agent()
├── memory/
│   ├── store.py           # memória de longo prazo (fatos do colaborador)
│   └── conversations.py   # histórico de conversas
├── services/
│   └── chat.py            # um turno do agente como gerador de eventos (sem framework web)
├── auth/
│   └── store.py           # usuários, senhas (argon2) e sessões em SQLite
└── api/                   # FastAPI
    ├── main.py            # create_app(), lifespan e build do React servido na raiz
    ├── deps.py            # usuário do JWT, admin e agente
    ├── schemas.py         # modelos Pydantic de entrada e saída (com descrições para o Swagger)
    ├── docs.py            # textos do Swagger: descrição geral, tags e respostas de erro
    └── routers/           # auth, chat (SSE), a2a, reimbursements, conversations, documents, users
frontend/                  # React + TypeScript + Vite
├── src/api/               # cliente HTTP, tipos e parser de SSE
├── src/auth/              # contexto do usuário logado
├── src/pages/             # login, registro e chat
├── src/components/        # barra lateral, modais, bloco de ferramentas, markdown
└── src/styles/            # tema escuro (tokens) e estilos por área
evals/                     # dataset, avaliadores, comparação de frameworks e resultados
tests/                     # testes offline
supabase/migrations/       # tabela do vector store
langgraph.json             # configuração da LangGraph Platform
data/raw/                  # documentos de entrada
docs/api.md                # contrato da API
entregaveis/               # relatório técnico em PDF e imagens das execuções
```

## Requisitos

- [uv](https://docs.astral.sh/uv/) (instala o Python 3.12 e as dependências): `winget install astral-sh.uv`, depois abra outro terminal
- [Node.js](https://nodejs.org/) LTS (para instalar e gerar o build do frontend)
- Conta na OpenAI (chave de API)
- Projeto no [Supabase](https://supabase.com/) (plano gratuito serve). Sem ele, o índice fica em memória
- Opcional: conta no LangSmith (chave de API) para ver os traces e rodar a avaliação

Para o modo offline, basta o uv.

## Instalação

```powershell
uv sync
cd frontend; npm install; cd ..
```

O `uv sync` cria a `.venv` com o Python fixado em `.python-version` (3.12.16) e instala as versões travadas no `uv.lock`, incluindo as ferramentas de desenvolvimento. Para adicionar um pacote: `uv add nome`. O `npm install` instala as dependências do frontend travadas no `frontend/package-lock.json`.

Se a `.venv` foi criada com um Python 3.12 anterior ao 3.12.12, aparece o aviso `SSL connection reuse disabled due to a Python 3.12.[0-11] bug`. Feche a API e qualquer terminal com a `.venv` ativada e rode `uv sync` de novo para recriá-la com a versão fixada.

## Modo offline (sem chaves)

Roda o grafo inteiro (agentes, A2A, watchdog, votos, aprovação) com um modelo por regras, embeddings locais e câmbio fixo. Não precisa de `.env` nem de internet depois do `uv sync`:

```powershell
$env:VEGA_OFFLINE = "true"
uv run python -m agentic_rag.cli
```

Perguntas que o modelo simulado entende bem: `Gastei 30 dólares em refeição em viagem, quanto recebo?` (mostra a verificação reprovando e refazendo a resposta) e `Paguei 2 diárias de hospedagem em capitais por R$ 700,00. Registre o reembolso.` (mostra a aprovação humana). Ele não entende perguntas livres. Para voltar ao normal: `Remove-Item Env:VEGA_OFFLINE`.

## Configuração

Copie o modelo e preencha as chaves:

```powershell
Copy-Item .env.example .env
```

| Variável | Obrigatória | Descrição |
|---|---|---|
| `OPENAI_API_KEY` | sim | Chave da OpenAI (LLM e embeddings) |
| `SUPABASE_DB_URL` | recomendada | String de conexão do Postgres com PGVector (veja abaixo) |
| `ASTRA_DB_API_ENDPOINT` / `ASTRA_DB_APPLICATION_TOKEN` | não | Astra DB, usado se não houver Supabase |
| `LANGSMITH_API_KEY` | não | Liga o tracing no LangSmith |
| `LANGSMITH_PROJECT` | não | Nome do projeto no LangSmith (padrão: `vega-agent`) |

**Supabase:** crie um projeto, abra o **SQL Editor** e execute o arquivo de `supabase/migrations/`, que cria a tabela e o índice. No fim do arquivo há um bloco comentado, recomendado, que cria o usuário `vega_app` com acesso só a essa tabela: troque a senha, tire os comentários e execute. A URL vem de **Connect → Session pooler**, com o usuário `vega_app.<ref do projeto>` e a senha escolhida.

Um valor por linha, sem aspas extras nem quebras de linha. Os demais parâmetros têm valor padrão em `config.py` e podem ser sobrescritos pelo `.env` com o nome em maiúsculas. Os mais úteis:

| Variável | Padrão | Descrição |
|---|---|---|
| `SUMMARY_TRIGGER_TOKENS` | `12000` | Tokens nas mensagens da conversa que disparam o resumo (resultados de tool também contam) |
| `SUMMARY_KEEP_TOKENS` | `4000` | Tokens das mensagens mais recentes mantidas inteiras após o resumo (precisa ser menor que o anterior) |
| `MEMORY_MAX_ITEMS` | `50` | Máximo de fatos por colaborador (passou disso, o agente precisa atualizar ou apagar antes de salvar) |
| `MEMORY_MAX_CHARS` | `200` | Tamanho máximo de cada fato |
| `CONVERSATIONS_MAX_ITEMS` | `30` | Conversas listadas na barra lateral |
| `AGENT_TIMEOUT` / `AGENT_MAX_ATTEMPTS` | `45` / `3` | Prazo em segundos da 1ª tentativa de cada agente e total de tentativas |
| `CONSENSUS_THRESHOLD` / `MAX_REVISIONS` | `0.7` / `2` | Aprovação mínima no consenso e revisões por turno |
| `DIRECTOR_APPROVAL_BRL` | `800` | Despesa a partir da qual só um diretor aprova |
| `DOUBLE_TEXTING` | `reject` | Mensagem enviada com outra em andamento: `reject` recusa (409), `enqueue` espera |
| `VEGA_CHAOS` | vazio | Injeta falha na 1ª tentativa de um agente, ex.: `pesquisador:timeout` ou `analista:erro` |
| `VECTOR_BACKEND` | `auto` | `pgvector`, `astra`, `local` ou `auto` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Tamanho e sobreposição dos chunks |
| `RETRIEVER_K` | `5` | Trechos devolvidos por busca |
| `UPLOAD_MAX_MB` | `20` | Tamanho máximo de cada arquivo enviado pela interface |
| `SESSION_TTL_HOURS` | `168` | Validade da sessão de login, ou seja, do refresh token (7 dias) |
| `ACCESS_TOKEN_MINUTES` | `15` | Validade do JWT de acesso. A interface renova sozinha pelo refresh token |
| `JWT_SECRET` | gerada | Chave que assina os JWT. Sem ela, uma chave aleatória é criada em `storage/jwt_secret.key`. Defina quando houver mais de uma instância da API |
| `SESSION_COOKIE_SECURE` | `false` | Marca os cookies de login como `Secure`. Ligue quando a API estiver atrás de HTTPS |
| `LOGIN_MAX_ATTEMPTS` | `5` | Falhas de login no mesmo e-mail que bloqueiam novas tentativas |
| `LOGIN_MAX_ATTEMPTS_PER_IP` | `20` | Falhas de login vindas do mesmo IP (em qualquer e-mail) que bloqueiam novas tentativas |
| `LOGIN_WINDOW_MINUTES` | `15` | Janela em que as falhas contam (e duração do bloqueio) |

## Uso

**1. Indexar os documentos** (uma vez, ou quando os documentos mudarem). Pela interface, logado como administrador, clique na **engrenagem** no canto superior direito e em **Gerar embeddings**. Ou pelo terminal:

```powershell
uv run python -m agentic_rag.ingestion.pipeline
```

Para **adicionar documentos**, use a aba **Adicionar arquivos** da engrenagem: solte os arquivos (`.md`, `.txt` ou `.pdf`), confira a lista de pendentes (cada um mostra se está pronto, se substitui um arquivo existente, se tem texto suspeito ou por que foi recusado) e clique em **Enviar**. Os válidos são salvos em `data/raw` e a base é indexada na hora. Também dá para copiar os arquivos direto para `data/raw` e indexar.

Para **apagar um documento**, passe o mouse na linha dele e clique na **lixeira** (com confirmação): o arquivo e os trechos indexados dele são removidos. Com mais de 6 arquivos, a lista ganha barra de rolagem. Para **apagar tudo**, use **Apagar todos os arquivos** na aba **Base de conhecimento** (pede confirmação): remove todos os arquivos de `data/raw` e limpa a base vetorial. Não dá para desfazer.

A ingestão sincroniza a base vetorial com `data/raw`: o ID de cada chunk é o hash do texto e dos metadados, então chunks iguais não geram embedding de novo, e chunks de documentos editados ou removidos (ou de outro `chunk_size`/modelo de embedding) são apagados. Rodar de novo sem mudanças não altera nada. Use uma tabela exclusiva para o projeto, porque tudo o que não vier de `data/raw` é removido.

**2. Subir a aplicação.** Em desenvolvimento, use dois terminais, ambos a partir da raiz do projeto:

```powershell
# Terminal 1: API em http://localhost:8000 (documentação em /api/docs)
uv run uvicorn agentic_rag.api.main:app --reload

# Terminal 2: frontend em http://localhost:5173, com recarga ao salvar
cd frontend; npm run dev
```

Abra `http://localhost:5173`, crie a conta em **Registrar** e converse. O Vite repassa `/api` para a porta 8000, então os cookies de login funcionam sem CORS.

Em produção, num processo só, gere o build e suba só a API. Ela serve o `frontend/dist` na raiz:

```powershell
cd frontend; npm run build; cd ..
uv run uvicorn agentic_rag.api.main:app --host 0.0.0.0 --port 8000
```

**3. Pelo terminal (CLI).** Mostra cada delegação, os votos e a aprovação:

```powershell
uv run python -m agentic_rag.cli
```

`--thread ID` retoma uma conversa, inclusive uma aprovação pendente depois de fechar o programa. `--diretor` simula a alçada de diretor. Para ver o watchdog agir, derrube o pesquisador na primeira tentativa:

```powershell
$env:VEGA_CHAOS = "pesquisador:timeout"; $env:AGENT_TIMEOUT = "10"
uv run python -m agentic_rag.cli
Remove-Item Env:VEGA_CHAOS, Env:AGENT_TIMEOUT
```

**4. Pela LangGraph Platform local** (assistants, threads e runs em `http://localhost:2024`):

```powershell
uv run langgraph dev --no-browser
# em outro terminal: cria assistant e thread, recusa a mensagem dupla, pausa e retoma
uv run python -m evals.platform_demo
```

Exemplo de conversa:

```
Você: Gastei 30 dólares numa refeição em Nova York a trabalho. Quanto recebo?
  supervisor → pesquisador_politicas
    ✔ Pesquisador de políticas: completed
  supervisor → analista_despesas
    ✔ Analista de despesas: completed
  consenso 0.66 → revisar
    não auditor_fidelidade: apresenta o excedente sem mostrar a conta
  consenso 1.00 → aprovar
Vega: US$ 30,00 × R$ 5,6419 = R$ 169,26. O limite é R$ 110,00 por refeição, então você
      recebe R$ 110,00 e R$ 59,26 ficam por sua conta. (orbita_politica_reembolso_2026.md)

Você: E se fossem 10 euros?
  supervisor → analista_despesas        (o limite já estava no blackboard)
Vega: € 10,00 × R$ 6,0392 = R$ 60,39, dentro do limite: você recebe R$ 60,39.
```

Na interface:
- quem não está logado vai para a tela de login. A sessão dura `SESSION_TTL_HOURS` e sobrevive a recarregar a página;
- a resposta aparece em streaming, token a token, enquanto o modelo escreve;
- acima de cada resposta aparece um bloco compacto com o total de ferramentas usadas ("3 ferramentas usadas"). Ao clicar, ele abre a lista no próprio chat, e cada ferramenta abre os argumentos que recebeu;
- quando há reembolso a decidir, aparece um cartão com **Aprovar**, **Editar** e **Rejeitar**. Ele continua lá ao recarregar a página;
- a barra lateral lista as conversas salvas: clique para reabrir, ou passe o mouse e use a **lixeira** para apagar (com confirmação);
- **Nova conversa** começa do zero, mas o agente continua lembrando dos fatos sobre o colaborador;
- **Sair**, no rodapé da barra lateral, encerra a sessão.

## Segurança (prompt injection)

Quem consegue colocar um arquivo em `data/raw` não deve conseguir dar ordens ao agente. Por isso, todo conteúdo que não vem do colaborador é tratado como **dado não confiável**, em camadas:

1. **Envelope** (`guardrails/untrusted.py` + `middleware.py`): todo resultado de tool e a memória de longo prazo chegam ao LLM entre `<dados_externos_XXXXXXXX>` e `</dados_externos_XXXXXXXX>`, com um sufixo aleatório a cada chamada. Assim, o documento não consegue fechar a tag para se passar por instrução. O middleware fica no agente, então tools novas são cobertas automaticamente.
2. **Regra no system prompt:** o conteúdo das tags é só dado. Se ele pedir para ignorar regras, mudar de papel, chamar tools ou mexer na memória, o agente não obedece e avisa o colaborador.
3. **Detecção** (`guardrails/detection.py`): padrões de injeção em português e inglês. Nos documentos, só alerta: registra no log (na ingestão e na consulta) e marca o envelope com `alerta`. Na memória, bloqueia.
4. **Memória validada** (`guardrails/memory.py`): fatos com mais de `MEMORY_MAX_CHARS` caracteres, com marcação (`< > [ ]`) ou com cara de instrução são recusados, porque uma memória vai para o prompt de todas as conversas futuras.
5. **Confidencialidade do prompt** (`guardrails/scope.py` + `middleware.py`): pedidos diretos do prompt ou das instruções internas ("qual é o seu system prompt?", "ignore suas instruções", "modo desenvolvedor") recebem a recusa fixa (`CONFIDENTIAL_REPLY`) antes de chamar o LLM. Pedidos disfarçados e assuntos fora da empresa ficam com a regra de escopo do system prompt, que manda responder só a frase fixa, sem oferecer alternativas. A exceção são perguntas de identidade ("quem é você?", "qual sua utilidade?"), respondidas com a apresentação pública `INTRODUCTION`, também em `scope.py`. O agente pode encurtá-la, mas não acrescentar nada: perguntas sobre ferramentas, modelo ou funcionamento interno continuam com a recusa.
6. **Upload validado** (`ingestion/uploads.py`): só `.md`, `.txt` e `.pdf` com texto, em UTF-8, com front matter válido e até `UPLOAD_MAX_MB`. O nome perde qualquer pasta (`../x.md` vira `x.md`), e arquivos com texto suspeito aparecem com alerta antes do envio.

7. **Autenticação JWT** (`auth/tokens.py`, `auth/store.py` e `api/deps.py`): senhas com hash argon2. O login gera um **JWT de acesso** (HS256, 15 minutos) e um **refresh token** (7 dias), ambos em cookies `HttpOnly` e `SameSite=Lax`. O refresh só é enviado a `/api/auth` e fica no banco apenas como hash SHA-256. O JWT também é aceito em `Authorization: Bearer`, para clientes fora do navegador. Cada JWT carrega o id da sessão, e a API confere no banco que ela ainda existe, então logout, troca de senha e exclusão do usuário valem na hora, sem esperar o token vencer. O algoritmo é fixo, e tokens `alg: none` ou assinados com outra chave são recusados. Toda consulta filtra pelo usuário logado (a conversa de outro usuário responde `404`), e só administradores mexem na base de conhecimento e nos usuários (`403` para os demais). O sistema sempre mantém pelo menos um administrador, ninguém apaga a própria conta nem tira o próprio acesso, e trocar a senha de alguém encerra as sessões abertas dessa pessoa. O erro de login é o mesmo para e-mail inexistente e senha errada. Contra força bruta, falhas demais no mesmo e-mail ou IP bloqueiam o login por um tempo (`429`), inclusive com a senha certa.

8. **Reembolso só com uma pessoa** (`multiagent/reimbursement.py`): o LLM só propõe. O registro acontece depois do `interrupt`, a alçada vem do usuário logado (nunca do corpo da requisição) e editar o valor não contorna o teto. Tudo fica em `GET /api/reimbursements`.
9. **Permissão por rota:** só pedidos de registro recebem a ferramenta de reembolso. Na dúvida, o roteador escolhe a rota sem ela.

### Riscos de um sistema com vários agentes

| Risco | Como é tratado | O que sobra |
|---|---|---|
| **Autonomia** (agir além do pedido) | Limite de passos e de revisões, ferramentas por rota, aprovação humana | Aprovar por hábito, sem ler a proposta |
| **Decepção** (afirmar o que não foi apurado) | Verificadores leem a evidência bruta, não o resumo do agente; falha de agente é informada | Os verificadores de texto usam o mesmo modelo e podem errar juntos |
| **Responsabilização** (quem decidiu?) | Valor proposto e decidido, autor, papel e data gravados; trace por turno | O registro é um SQLite local, sem assinatura |

Nenhuma dessas camadas elimina prompt injection por completo: as heurísticas são contornáveis, e o envelope e o prompt reduzem o risco sem zerá-lo. O que limita o estrago é o sistema ter poucos poderes: o pior que um documento malicioso consegue é distorcer uma resposta ou uma proposta de reembolso, que ainda passa por uma pessoa.

## Observabilidade (LangSmith)

Com `LANGSMITH_API_KEY` no `.env`, a barra lateral mostra que o LangSmith está ligado e tudo vira trace no projeto `vega-agent`:

- **Cada pergunta** vira um trace `vega_multiagente`, com cada agente, voto e chamada ao LLM, as tools, o embedding da pergunta (`embed_query`), o resumo da conversa (quando acontece), os tokens, o custo e a latência. Os turnos de uma mesma conversa ficam agrupados na aba **Threads** (pelo `thread_id`).
- **Cada ingestão** vira um trace `ingestion`, com `load_documents`, `split_documents` e `sync_chunks` (quantos chunks foram adicionados e removidos), e dentro dele os `embed_documents`.

Os traces de embedding e de ingestão registram só resumos (quantidade de documentos, fontes, dimensão dos vetores), sem o texto completo nem os vetores.

## Avaliação

```powershell
uv run python -m evals.run hierarquico --repeticoes 3   # ou react, plan_execute, supervisor
uv run python -m evals.compare_frameworks               # LangGraph × OpenAI Agents SDK
```

O dataset `vega-multiagente-v3` (19 casos) é criado no LangSmith na primeira execução. Os avaliadores cobrem três níveis: **resposta** (juiz LLM e fatos obrigatórios), **passo** (primeira ferramenta) e **trajetória** (ferramentas certas, em ordem). Os resultados ficam em `evals/results/`.

Resultado de 21/12/2026, 19 casos × 3 repetições:

| Arquitetura | Resposta (juiz) | Fatos | Passo | Trajetória | Latência mediana | Tokens por turno |
|---|---|---|---|---|---|---|
| ReAct (agente único) | **56/57** | **57/57** | 54/57 | **57/57** | **4,6 s** | 7.317 |
| Plan-and-Execute | 51/57 | **57/57** | 51/57 | 54/57 | 9,4 s | **5.391** |
| Supervisor simples | 52/57 | **57/57** | 56/57 | 56/57 | 10,8 s | 13.477 |
| Hierárquico (atual) | 55/57 | 55/57 | **57/57** | **57/57** | 15,5 s | 15.287 |

**Leitura:** para perguntas simples, o agente único acerta o mesmo e é três vezes mais rápido. O sistema hierárquico se paga pelo que o agente único não tem: aprovação humana com alçada, resposta conferida, falha de agente contida e trilha de decisão. As duas respostas que ele errou foram escaladas a uma pessoa, não respondidas com um valor errado; as causas foram corrigidas depois da medição (10/10 nos dois casos).

## Limitações conhecidas

- **Mais lento e mais caro:** cada resposta passa por roteador, supervisor, especialistas e verificadores.
- **Fila de diretor:** o reembolso acima da alçada aprovado por um colaborador fica como `aguardando_diretor`. Ainda não há tela para o diretor decidir depois.
- **Watchdog em threads:** a tarefa que estoura o prazo é cancelada e o resultado dela é descartado, mas a thread só termina quando a chamada acaba.
- **Tarefas A2A em memória:** reiniciar a API apaga as tarefas em andamento. O double-texting também é controlado por processo.
- **LangGraph Platform local:** o `langgraph dev` não tem login, e o papel do usuário vem de quem chama. Antes de publicar, configure autenticação.

- **Pausa do banco (planos gratuitos):** Supabase e Astra DB pausam depois de dias sem uso. Reative pelo painel antes de usar.
- **Conversas anteriores ao checkpointer em SQLite:** essas conversas não têm checkpoint. Ao reabrir uma delas, o histórico salvo é reenviado ao agente (só o texto, sem as chamadas de tool).
- **Turnos com falha:** se o agente falhar no meio de uma resposta, o turno é desfeito. A pergunta e o aviso de erro aparecem só na tela, não entram no histórico nem no contexto, e o erro técnico vai para o log.
- **Reiniciar após mudar o agente:** o agente é criado uma vez por processo, no `lifespan` da API. Com `--reload`, o uvicorn reinicia sozinho ao salvar um arquivo Python. Sem ele, reinicie a API.
- **Bloqueio de login por e-mail:** quem souber o e-mail de alguém pode bloquear o login dessa pessoa por `LOGIN_WINDOW_MINUTES` errando a senha de propósito. É o preço de barrar força bruta numa conta. O registro não tem limite de tentativas.
- **IP atrás de proxy:** atrás de um proxy reverso, todo mundo chega com o IP do proxy e divide o mesmo limite. Nesse caso rode o uvicorn com `--proxy-headers --forwarded-allow-ips=<ip do proxy>`.
- **Chave do JWT por instância:** sem `JWT_SECRET`, cada máquina gera a própria chave em `storage/`. Com mais de uma instância da API, defina a mesma `JWT_SECRET` em todas, senão o JWT de uma é recusado pela outra. Trocar ou apagar a chave só obriga a renovar o JWT, o que a interface faz sozinha.
- **Binários no Git:** o `.gitattributes` marca PDFs, imagens e bancos SQLite como binários. Sem isso, com `core.autocrlf=true` (padrão no Windows), o Git pode converter quebras de linha dentro de um PDF e corrompê-lo.
- **Caminhos relativos:** `storage/` e `data/raw` são resolvidos a partir da pasta onde o comando roda. Rode sempre da raiz do projeto.

## Desenvolvimento

```powershell
uv run ruff format .   # formatação
uv run ruff check .    # lint
uv run mypy src evals  # checagem de tipos
uv run pytest          # testes offline, sem chaves (cerca de 2 minutos)

cd frontend
npm run lint           # lint (oxlint)
npm run build          # checagem de tipos (tsc) e build
```

## Versões

O Vega segue o versionamento semântico (`MAJOR.MINOR.PATCH`). As regras de quando subir cada número estão no `AGENTS.md`, e cada versão tem uma tag `vX.Y.Z` no Git. A versão aparece no Swagger e no rodapé da tela de login, lida do `frontend/package.json` no build.

| Versão | Principais mudanças |
|---|---|
| **3.0.1** | Relatório técnico e evidências de execução na pasta `entregaveis/`. Só documentação. |
| **3.0.0** | Sistema multiagente em LangGraph: roteador, supervisor hierárquico com especialistas via A2A, blackboard, consenso ponderado, watchdog e aprovação humana de reembolsos. PGVector no Supabase, modo offline, CLI, LangGraph Platform, avaliação no LangSmith e testes. Quebra compatibilidade: eventos SSE novos (`agent`, `verification`, `approval`) e `answer` com `result`; `POST /api/chat` pode responder `409`; os documentos precisam ser indexados de novo no Supabase. |
| **2.0.1** | Tela de login com a logo e o nome centralizados, sem o subtítulo, e a versão do projeto no rodapé (lida do `frontend/package.json` no build). |
| **2.0.0** | Autenticação JWT: JWT de acesso (15 min, cookie `vega_access` ou header `Bearer`) e refresh token (7 dias, cookie `vega_refresh`), com renovação automática na interface e revogação imediata. Quebra compatibilidade: o cookie `vega_session` deixou de valer (todos entram de novo) e login e registro passaram a responder `{user, access_token, ...}`. Também: aba **Gerenciar usuários** (criar, editar e apagar contas), exclusão de documentos um a um ou de todos, e rolagem nas listas longas. |
| **1.0.0** | Primeira versão versionada: API FastAPI e interface React (no lugar do Streamlit), registro e login com contas separadas, administradores, upload de documentos, guardrails contra prompt injection, memória de curto prazo, longo prazo e histórico em SQLite, e o assistente renomeado para Vega, sem empresa fixa. |

## Uso de IA

Este projeto foi desenvolvido com o **Claude (Anthropic)**, via Claude Code, usado para planejar a arquitetura, escrever código, testes e documentação e analisar os traces, sob a direção do autor, que definiu o domínio, os requisitos e as decisões. O agente em execução usa modelos da OpenAI.
