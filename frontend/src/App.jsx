import { useState, useRef, useEffect } from 'react'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

function CitationLink({ paperId }) {
  const arxivUrl = `https://arxiv.org/abs/${paperId.replace(/v\d+$/, '')}`
  return (
    <a
      href={arxivUrl}
      target="_blank"
      rel="noopener noreferrer"
      className="citation"
    >
      [{paperId}]
    </a>
  )
}

function renderAnswerWithCitations(text) {
  const parts = text.split(/(\[\d{4}\.\d+v\d+\])/g)
  return parts.map((part, i) => {
    const m = part.match(/^\[(\d{4}\.\d+v\d+)\]$/)
    if (m) return <CitationLink key={i} paperId={m[1]} />
    return <span key={i}>{part}</span>
  })
}

function Message({ role, content, sources }) {
  return (
    <div className={`msg msg-${role}`}>
      <div className="msg-role">{role === 'user' ? 'you' : 'assistant'}</div>
      <div className="msg-content">
        {role === 'assistant' ? renderAnswerWithCitations(content) : content}
      </div>
      {sources && sources.length > 0 && (
        <details className="sources">
          <summary>sources ({sources.length})</summary>
          <ul>
            {sources.map((s, i) => (
              <li key={i}>
                <a
                  href={`https://arxiv.org/abs/${s.paper_id.replace(/v\d+$/, '')}`}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  [{s.paper_id}]
                </a>{' '}
                {s.title}{' '}
                <span className="section">({s.section})</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}

export default function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  async function ask() {
    const q = input.trim()
    if (!q || loading) return
    setError('')
    setMessages((m) => [...m, { role: 'user', content: q }])
    setInput('')
    setLoading(true)

    try {
      const r = await fetch(`${API_URL}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, top_k: 5 }),
      })
      if (!r.ok) {
        const txt = await r.text()
        throw new Error(`server error ${r.status}: ${txt}`)
      }
      const data = await r.json()
      setMessages((m) => [
        ...m,
        { role: 'assistant', content: data.answer, sources: data.sources },
      ])
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  function onKey(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      ask()
    }
  }

  const examples = [
    'what is retrieval augmented generation',
    'recent advances in attention mechanisms',
    'how do diffusion models work',
  ]

  return (
    <div className="app">
      <header>
        <h1>arxiv assistant</h1>
        <p>ask questions about recent ml/cs papers. answers grounded in arxiv.</p>
      </header>

      <div className="chat">
        {messages.length === 0 && (
          <div className="empty">
            <p>try one of these:</p>
            <div className="examples">
              {examples.map((ex) => (
                <button
                  key={ex}
                  className="example-chip"
                  onClick={() => setInput(ex)}
                >
                  {ex}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((m, i) => (
          <Message key={i} {...m} />
        ))}

        {loading && (
          <div className="msg msg-assistant">
            <div className="msg-role">assistant</div>
            <div className="msg-content loading">searching papers...</div>
          </div>
        )}

        {error && <div className="error">error: {error}</div>}

        <div ref={bottomRef} />
      </div>

      <div className="composer">
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={onKey}
          placeholder="ask a question about ml papers (enter to send, shift+enter for newline)"
          rows={2}
          disabled={loading}
        />
        <button onClick={ask} disabled={loading || !input.trim()}>
          {loading ? '...' : 'ask'}
        </button>
      </div>

      <footer>
        backend: {API_URL} • {messages.length} messages
      </footer>
    </div>
  )
}