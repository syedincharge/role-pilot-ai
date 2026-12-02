import { useState } from 'react'

type Candidate = {
  name: string | null
  score: number
  evidence: Record<string, string[]>
  draft: { questions: string[]; email: string }
}
type Review = Record<string, Candidate>

const DEFAULT_JD =
  'Senior backend engineer. Must run Kafka in production, deploy on AWS, and operate Kubernetes. Strong communicator.'

async function call(url: string, body: unknown) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const data = await res.json()
  if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : res.statusText)
  return data
}

export default function App() {
  const [jd, setJd] = useState(DEFAULT_JD)
  const [threadId, setThreadId] = useState<string | null>(null)
  const [review, setReview] = useState<Review | null>(null)
  const [selected, setSelected] = useState<number[]>([])
  const [status, setStatus] = useState('')
  const [busy, setBusy] = useState(false)

  async function start() {
    setBusy(true)
    setReview(null)
    setSelected([])
    setStatus('Running 4 agents. This takes about a minute...')
    try {
      const data = await call('/api/runs', { job_id: 809, jd_text: jd })
      setThreadId(data.thread_id)
      setReview(data.review)
      setStatus(`Paused for your approval (run ${data.thread_id}).`)
    } catch (e) {
      setStatus(`Error: ${(e as Error).message}`)
    } finally {
      setBusy(false)
    }
  }

  async function approve() {
    setBusy(true)
    try {
      const data = await call(`/api/runs/${threadId}/approve`, { selected_ids: selected })
      setStatus(`Emails sent to: ${data.sent.join(', ')}`)
      setReview(null)
    } catch (e) {
      setStatus(`Error: ${(e as Error).message}`)
    } finally {
      setBusy(false)
    }
  }

  const toggle = (id: number) =>
    setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]))

  return (
    <div style={{ maxWidth: 800, margin: '2rem auto', textAlign: 'left' }}>
      <h1>RolePilot AI</h1>
      <textarea rows={4} style={{ width: '100%' }} value={jd} onChange={(e) => setJd(e.target.value)} />
      <button onClick={start} disabled={busy}>Find candidates</button>
      <p><b>{status}</b></p>

      {review && Object.entries(review).map(([id, c]) => (
        <div key={id} style={{ border: '1px solid #888', borderRadius: 8, padding: 12, margin: '12px 0' }}>
          <label>
            <input type="checkbox" checked={selected.includes(Number(id))} onChange={() => toggle(Number(id))} />
            {' '}<b>{c.name}</b> (id {id}), score {c.score}
          </label>
          <ul>
            {Object.entries(c.evidence).map(([req, quotes]) => (
              <li key={req}><b>{req}:</b> "{quotes[0]}"</li>
            ))}
          </ul>
          <details>
            <summary>Draft email</summary>
            <pre style={{ whiteSpace: 'pre-wrap' }}>{c.draft.email}</pre>
          </details>
        </div>
      ))}

      {review && (
        <button onClick={approve} disabled={busy || selected.length === 0}>
          Approve and send ({selected.length})
        </button>
      )}
    </div>
  )
}
