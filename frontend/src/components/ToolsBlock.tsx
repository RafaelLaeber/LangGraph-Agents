import type { AgentStep, ToolCall, Verification } from '../api/types'

const AGENT_STATUS: Record<AgentStep['status'], string> = {
  submitted: 'na fila',
  working: 'em andamento',
  completed: 'concluído',
  failed: 'falhou',
}

const DECISION: Record<Verification['decision'], string> = {
  aprovar: 'aprovada',
  revisar: 'pediu revisão',
  escalar: 'escalada para uma pessoa',
}

/** Resumo de uma linha dos argumentos (ex.: a query da busca). */
function preview(args: Record<string, unknown>): string {
  const first = Object.values(args)[0]
  if (first === undefined) return ''
  return typeof first === 'string' ? first : JSON.stringify(first)
}

function percent(value: number): string {
  return value.toLocaleString('pt-BR', { style: 'percent', maximumFractionDigits: 0 })
}

type Props = { tools: ToolCall[]; agents?: AgentStep[]; verifications?: Verification[] }

export default function ToolsBlock({ tools, agents = [], verifications = [] }: Props) {
  const parts: string[] = []
  if (tools.length) {
    parts.push(tools.length === 1 ? '1 ferramenta usada' : `${tools.length} ferramentas usadas`)
  }
  if (agents.length) {
    parts.push(agents.length === 1 ? '1 agente acionado' : `${agents.length} agentes acionados`)
  }
  const last = verifications.at(-1)
  if (last) parts.push(`verificação: ${DECISION[last.decision]}`)
  if (parts.length === 0) return null

  return (
    <details className="tools">
      <summary>
        <b>{parts.join(' · ')}</b>
      </summary>
      <div className="tools-list">
        {agents.length > 0 && (
          <ul className="agent-list" aria-label="Agentes acionados">
            {agents.map((a) => (
              <li className="agent-item" key={a.task_id}>
                <span className="agent-label">{a.label}</span>
                <span className="agent-status" data-status={a.status}>
                  {AGENT_STATUS[a.status]}
                </span>
              </li>
            ))}
          </ul>
        )}
        {tools.map((tool, i) => (
          <details className="tool-item" key={`${tool.name}-${i}`}>
            <summary>
              <span className="tool-name">{tool.name}</span>
              <span className="tool-preview">{preview(tool.args)}</span>
            </summary>
            <pre className="tool-args">{JSON.stringify(tool.args, null, 2)}</pre>
          </details>
        ))}
        {verifications.map((v, i) => (
          <details className="tool-item" key={i}>
            <summary>
              <span className="tool-name">
                verificação{verifications.length > 1 ? ` ${i + 1}` : ''}
              </span>
              <span className="tool-preview">
                {DECISION[v.decision]} · pontuação {percent(v.score)}
              </span>
            </summary>
            <ul className="vote-list" aria-label="Votos">
              {v.votes.map((vote, j) => (
                <li key={`${vote.voter}-${j}`}>
                  <b>{vote.voter}</b> {vote.approve ? 'aprovou' : 'reprovou'} (peso{' '}
                  {vote.weight.toLocaleString('pt-BR')}): {vote.reason}
                </li>
              ))}
            </ul>
          </details>
        ))}
      </div>
    </details>
  )
}
