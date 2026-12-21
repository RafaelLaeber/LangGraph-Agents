import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError, streamChat, streamResume } from '../api/client'
import type {
  AgentStep,
  Approval,
  ApprovalDecision,
  ChatEvent,
  ConversationSummary,
  ToolCall,
  Verification,
} from '../api/types'

export type UiMessage = {
  role: 'user' | 'assistant'
  content: string
  tools: ToolCall[]
  /** Agentes e verificações só existem na tela: o histórico da API não os devolve. */
  agents?: AgentStep[]
  verifications?: Verification[]
  /** Turno pausado à espera de aprovação: a resposta da retomada substitui esta mensagem. */
  paused?: boolean
  /** Mensagem de erro do turno: só existe na tela, não vai para o histórico. */
  error?: boolean
}

export type LiveTurn = {
  text: string
  status: string
  tools: ToolCall[]
  agents: AgentStep[]
  verifications: Verification[]
}

type TurnResult = LiveTurn & {
  final: { content: string; tools: ToolCall[] } | null
  approval: Approval | null
  failure: string | null
  /** Status HTTP quando a requisição foi recusada antes do stream. */
  httpStatus: number | null
}

const THINKING = 'Pensando…'

function errorText(err: unknown): string {
  return err instanceof ApiError ? err.message : 'Não consegui responder agora. Tente de novo.'
}

/** Vários eventos chegam para o mesmo `task_id`: atualiza o item em vez de repetir. */
function upsertAgent(agents: AgentStep[], step: AgentStep): AgentStep[] {
  return agents.some((a) => a.task_id === step.task_id)
    ? agents.map((a) => (a.task_id === step.task_id ? step : a))
    : [...agents, step]
}

/** Consome o stream de um turno (chat ou retomada), atualizando a tela a cada evento. */
async function readTurn(
  events: AsyncGenerator<ChatEvent>,
  signal: AbortSignal,
  onLive: (live: LiveTurn) => void,
  onConversation: (id: string) => void,
): Promise<TurnResult> {
  const turn: TurnResult = {
    text: '',
    status: THINKING,
    tools: [],
    agents: [],
    verifications: [],
    final: null,
    approval: null,
    failure: null,
    httpStatus: null,
  }
  const show = () =>
    onLive({
      text: turn.text,
      status: turn.status,
      tools: [...turn.tools],
      agents: turn.agents,
      verifications: turn.verifications,
    })

  try {
    for await (const ev of events) {
      if (signal.aborted) break
      switch (ev.type) {
        case 'conversation':
          onConversation(ev.data.id)
          break
        case 'token':
          turn.text += ev.data.text
          turn.status = THINKING
          show()
          break
        case 'reset':
          turn.text = ''
          turn.status = THINKING
          show()
          break
        case 'tool':
          turn.tools.push(ev.data)
          turn.text = ''
          turn.status = `Usando ${ev.data.name}…`
          show()
          break
        case 'agent':
          turn.agents = upsertAgent(turn.agents, ev.data)
          turn.status =
            ev.data.status === 'submitted' || ev.data.status === 'working'
              ? `${ev.data.label} em andamento…`
              : THINKING
          show()
          break
        case 'verification':
          turn.verifications = [...turn.verifications, ev.data]
          show()
          break
        case 'approval':
          turn.approval = ev.data
          break
        case 'answer':
          turn.final = ev.data
          break
        case 'error':
          turn.failure = ev.data.message
          break
        case 'done':
          break
      }
    }
  } catch (err) {
    if (!(err instanceof DOMException && err.name === 'AbortError')) {
      turn.failure = errorText(err)
      turn.httpStatus = err instanceof ApiError && err.status ? err.status : null
    }
  }
  return turn
}

function errorMessage(content: string): UiMessage {
  return { role: 'assistant', content, tools: [], error: true }
}

/** Acrescenta o resultado do turno, juntando com a parte que ficou pausada antes dele. */
function appendTurn(messages: UiMessage[], turn: TurnResult): UiMessage[] {
  const last = messages.at(-1)
  const paused = last?.paused ? last : null
  const base = paused ? messages.slice(0, -1) : messages
  const tools = [...(paused?.tools ?? []), ...turn.tools]
  const agents = turn.agents.reduce(upsertAgent, paused?.agents ?? [])
  const verifications = [...(paused?.verifications ?? []), ...turn.verifications]

  if (turn.approval) {
    // Turno pausado: não há resposta ainda, então o texto parcial transmitido é descartado.
    if (!tools.length && !agents.length && !verifications.length) return base
    return [
      ...base,
      { role: 'assistant', content: '', tools, agents, verifications, paused: true },
    ]
  }
  const content = turn.final?.content ?? turn.text
  if (!turn.final && !content) return messages
  return [
    ...base,
    {
      role: 'assistant',
      content,
      tools: turn.final?.tools.length ? turn.final.tools : tools,
      agents,
      verifications,
    },
  ]
}

export function useChat() {
  const [conversations, setConversations] = useState<ConversationSummary[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [messages, setMessages] = useState<UiMessage[]>([])
  const [live, setLive] = useState<LiveTurn | null>(null)
  const [approval, setApproval] = useState<Approval | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const busy = live !== null

  const refreshConversations = useCallback(async () => {
    try {
      setConversations(await api.listConversations())
    } catch {
      /* a lista é secundária: mantém a anterior */
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    api
      .listConversations()
      .then((list) => !cancelled && setConversations(list))
      .catch(() => undefined)
    return () => {
      cancelled = true
      abortRef.current?.abort()
    }
  }, [])

  const newConversation = useCallback(() => {
    setActiveId(null)
    setMessages([])
    setApproval(null)
    setLoadError(null)
  }, [])

  const openConversation = useCallback(async (id: string) => {
    setLoadError(null)
    try {
      const conv = await api.getConversation(id)
      setActiveId(conv.id)
      setMessages(conv.messages.map((m) => ({ role: m.role, content: m.content, tools: m.tools })))
      setApproval(conv.pending_approval ?? null)
    } catch (err) {
      setLoadError(errorText(err))
      void refreshConversations()
    }
  }, [refreshConversations])

  const removeConversation = useCallback(
    async (id: string) => {
      try {
        await api.deleteConversation(id)
      } catch (err) {
        // 404: já não existe, então só some da lista.
        if (!(err instanceof ApiError && err.status === 404)) {
          setLoadError(errorText(err))
          return
        }
      }
      if (id === activeId) newConversation()
      await refreshConversations()
    },
    [activeId, newConversation, refreshConversations],
  )

  /** Pergunta ao servidor se a conversa ainda espera aprovação (depois de erro ou 409). */
  const syncApproval = useCallback(async (id: string) => {
    try {
      setApproval((await api.getConversation(id)).pending_approval ?? null)
    } catch {
      /* sem resposta: mantém o que está na tela */
    }
  }, [])

  const startLive = useCallback(() => {
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setLoadError(null)
    setLive({ text: '', status: THINKING, tools: [], agents: [], verifications: [] })
    return ctrl
  }, [])

  /** Devolve `false` quando o servidor não aceitou a mensagem (409), para ela não se perder. */
  const send = useCallback(
    async (text: string): Promise<boolean> => {
      const message = text.trim()
      if (!message || busy || approval) return false
      const ctrl = startLive()
      const wasNew = activeId === null
      let convId = activeId
      const sent: UiMessage = { role: 'user', content: message, tools: [] }
      setMessages((prev) => [...prev, sent])

      const turn = await readTurn(
        streamChat(activeId, message, ctrl.signal),
        ctrl.signal,
        setLive,
        (id) => {
          convId = id
          setActiveId(id)
        },
      )
      if (ctrl.signal.aborted) return true

      if (turn.httpStatus === 409) {
        setMessages((prev) => prev.filter((m) => m !== sent))
        setLoadError(turn.failure)
        if (convId) await syncApproval(convId)
        setLive(null)
        return false
      }
      if (turn.failure !== null) {
        const failure = turn.failure
        setMessages((prev) => [...prev, errorMessage(failure)])
        // O turno foi desfeito no servidor: uma conversa nova continua sem existir.
        if (wasNew) setActiveId(null)
      } else {
        setMessages((prev) => appendTurn(prev, turn))
        setApproval(turn.approval)
      }
      setLive(null)
      if (wasNew || convId) void refreshConversations()
      return true
    },
    [activeId, approval, busy, startLive, syncApproval, refreshConversations],
  )

  const resume = useCallback(
    async (decision: ApprovalDecision) => {
      if (!activeId || !approval || busy) return
      const ctrl = startLive()
      const turn = await readTurn(
        streamResume(activeId, decision, ctrl.signal),
        ctrl.signal,
        setLive,
        () => undefined,
      )
      if (ctrl.signal.aborted) return

      if (turn.failure !== null) {
        if (turn.httpStatus === 409) {
          setLoadError(turn.failure)
        } else {
          const failure = turn.failure
          setMessages((prev) => [...prev, errorMessage(failure)])
        }
        await syncApproval(activeId)
      } else {
        setMessages((prev) => appendTurn(prev, turn))
        if (turn.approval || turn.final) setApproval(turn.approval)
        else await syncApproval(activeId)
      }
      setLive(null)
      void refreshConversations()
    },
    [activeId, approval, busy, startLive, syncApproval, refreshConversations],
  )

  return {
    conversations,
    activeId,
    messages,
    live,
    approval,
    busy,
    loadError,
    send,
    resume,
    newConversation,
    openConversation,
    removeConversation,
  }
}
