import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import type { Approval, ApprovalChanges, ApprovalDecision } from '../api/types'

type Props = {
  approval: Approval
  busy: boolean
  onDecide: (decision: ApprovalDecision) => void
}

function brl(value: number): string {
  return value.toLocaleString('pt-BR', { style: 'currency', currency: 'BRL' })
}

function Warnings({ items }: { items: string[] }) {
  if (items.length === 0) return null
  return (
    <div className="approval-warnings">
      <b>Avisos</b>
      <ul>
        {items.map((item, i) => (
          <li key={i}>{item}</li>
        ))}
      </ul>
    </div>
  )
}

export default function ApprovalCard({ approval, busy, onDecide }: Props) {
  const [editing, setEditing] = useState(false)
  const [comment, setComment] = useState('')
  const [amount, setAmount] = useState(String(approval.amount_brl))
  const [category, setCategory] = useState(approval.category)
  const [description, setDescription] = useState(approval.description)
  const cardRef = useRef<HTMLElement>(null)
  const formRef = useRef<HTMLFormElement>(null)
  const editRef = useRef<HTMLButtonElement>(null)
  const wasEditing = useRef(false)

  // O campo de mensagem fica desabilitado: leva o foco para o que precisa de decisão.
  useEffect(() => {
    cardRef.current?.focus({ preventScroll: true })
  }, [])

  useEffect(() => {
    if (editing) formRef.current?.querySelector<HTMLElement>('input, textarea')?.focus()
    else if (wasEditing.current) editRef.current?.focus()
    wasEditing.current = editing
  }, [editing])

  function decide(action: ApprovalDecision['action'], changes?: ApprovalChanges) {
    onDecide({ action, changes, comment: comment.trim() || undefined })
  }

  function submitEdit(e: FormEvent) {
    e.preventDefault()
    decide('edit', {
      amount_brl: Number(amount),
      category: category.trim(),
      description: description.trim(),
    })
  }

  const commentField = (
    <label className="approval-field">
      <span>Comentário (opcional)</span>
      <input
        type="text"
        value={comment}
        disabled={busy}
        onChange={(e) => setComment(e.target.value)}
      />
    </label>
  )

  return (
    <section
      className="approval"
      ref={cardRef}
      tabIndex={-1}
      aria-labelledby="approval-title"
      aria-busy={busy}
    >
      <h2 id="approval-title">Reembolso aguardando aprovação</h2>

      {approval.requires_director && (
        <p className="approval-badge">Exige aprovação da diretoria</p>
      )}
      {!editing && (
        <dl className="approval-data">
          <dt>Valor</dt>
          <dd>{brl(approval.amount_brl)}</dd>
          <dt>Limite</dt>
          <dd>{approval.limit_brl === null ? 'Não informado' : brl(approval.limit_brl)}</dd>
          <dt>Categoria</dt>
          <dd>{approval.category}</dd>
          <dt>Descrição</dt>
          <dd>{approval.description}</dd>
        </dl>
      )}
      <Warnings items={approval.warnings} />

      {editing ? (
        <form ref={formRef} onSubmit={submitEdit}>
          <label className="approval-field">
            <span>Valor (R$)</span>
            <input
              type="number"
              min="0.01"
              step="0.01"
              required
              value={amount}
              disabled={busy}
              onChange={(e) => setAmount(e.target.value)}
            />
          </label>
          <label className="approval-field">
            <span>Categoria</span>
            <input
              type="text"
              required
              value={category}
              disabled={busy}
              onChange={(e) => setCategory(e.target.value)}
            />
          </label>
          <label className="approval-field">
            <span>Descrição</span>
            <textarea
              rows={3}
              required
              value={description}
              disabled={busy}
              onChange={(e) => setDescription(e.target.value)}
            />
          </label>
          {commentField}
          <div className="approval-actions">
            <button className="btn btn-primary" type="submit" disabled={busy}>
              Enviar alterações
            </button>
            <button className="btn" type="button" disabled={busy} onClick={() => setEditing(false)}>
              Cancelar
            </button>
          </div>
        </form>
      ) : (
        <>
          {commentField}
          <div className="approval-actions">
            <button
              className="btn btn-primary"
              type="button"
              disabled={busy}
              onClick={() => decide('approve')}
            >
              Aprovar
            </button>
            <button
              className="btn"
              type="button"
              ref={editRef}
              disabled={busy}
              onClick={() => setEditing(true)}
            >
              Editar
            </button>
            <button
              className="btn btn-danger"
              type="button"
              disabled={busy}
              onClick={() => decide('reject')}
            >
              Rejeitar
            </button>
          </div>
        </>
      )}
    </section>
  )
}
