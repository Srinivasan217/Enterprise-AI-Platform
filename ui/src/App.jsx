import { useCallback, useEffect, useState } from 'react'
import './App.css'

const API_URL = 'http://127.0.0.1:8000'

function formatNumber(value) {
  return Number(value || 0).toLocaleString('en-IN')
}

function formatDate(value) {
  if (!value) return '—'

  return new Date(value).toLocaleString('en-IN', {
    dateStyle: 'medium',
    timeStyle: 'short',
  })
}

function App() {
  const [page, setPage] = useState('dashboard')

  // Dashboard state
  const [usage, setUsage] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [lastUpdated, setLastUpdated] = useState(null)

  // Chat state
  const [query, setQuery] = useState('')
  const [messages, setMessages] = useState([])
  const [conversationId, setConversationId] = useState(null)
  const [sending, setSending] = useState(false)
  const [chatError, setChatError] = useState('')

  const loadUsage = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      const response = await fetch(`${API_URL}/usage`)

      if (!response.ok) {
        throw new Error(`API returned HTTP ${response.status}`)
      }

      const data = await response.json()
      setUsage(data)
      setLastUpdated(new Date())
    } catch (err) {
      setError(
        `${err.message}. Check that FastAPI is running on port 8000 and that CORS allows the frontend origin.`
      )
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadUsage()
  }, [loadUsage])

  const startNewConversation = () => {
    setMessages([])
    setConversationId(null)
    setQuery('')
    setChatError('')
  }

  const updateAssistantMessage = (messageId, content) => {
    setMessages((previous) =>
      previous.map((message) =>
        message.id === messageId
          ? { ...message, content }
          : message
      )
    )
  }

  const sendMessage = async (event) => {
    event.preventDefault()

    const userQuery = query.trim()

    if (!userQuery || sending) return

    setQuery('')
    setChatError('')
    setSending(true)

    const userMessageId = Date.now()
    const assistantMessageId = userMessageId + 1

    setMessages((previous) => [
      ...previous,
      {
        id: userMessageId,
        role: 'user',
        content: userQuery,
      },
      {
        id: assistantMessageId,
        role: 'assistant',
        content: '',
      },
    ])

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
        },
        body: JSON.stringify({
          query: userQuery,
          conversation_id: conversationId,
        }),
      })

      if (!response.ok) {
        let detail = `HTTP ${response.status}`

        try {
          const errorData = await response.json()
          detail = errorData.detail || detail
        } catch {
          // Keep the HTTP error message.
        }

        throw new Error(detail)
      }

      if (!response.body) {
        throw new Error('The server did not return a response stream.')
      }

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      let answer = ''

      const processEvent = (eventText) => {
        const lines = eventText.split('\n')

        for (const line of lines) {
          if (!line.startsWith('data:')) continue

          const dataText = line.slice(5).trim()

          if (!dataText) continue

          let data

          try {
            data = JSON.parse(dataText)
          } catch {
            continue
          }

          if (data.conversation_id) {
            setConversationId(data.conversation_id)
          }

          if (typeof data.delta === 'string') {
            answer += data.delta
            updateAssistantMessage(assistantMessageId, answer)
          }

          if (data.done) {
            // The stream has completed.
          }
        }
      }

      while (true) {
        const { value, done } = await reader.read()

        if (done) break

        buffer += decoder.decode(value, { stream: true })

        const events = buffer.split('\n\n')
        buffer = events.pop() || ''

        for (const eventText of events) {
          processEvent(eventText)
        }
      }

      buffer += decoder.decode()

      if (buffer.trim()) {
        processEvent(buffer)
      }

      if (!answer) {
        updateAssistantMessage(
          assistantMessageId,
          'The server completed the request but returned no answer text.'
        )
      }

      loadUsage()
    } catch (err) {
      setChatError(err.message)

      updateAssistantMessage(
        assistantMessageId,
        `Sorry, I could not complete your request. ${err.message}`
      )
    } finally {
      setSending(false)
    }
  }

  const summary = usage?.summary || {}
  const operations = usage?.by_operation || []
  const records = usage?.recent_records || []

  const maxTokens = Math.max(
    ...operations.map((item) => Number(item.total_tokens || 0)),
    1
  )

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">AI</div>
          <div>
            <h2>Enterprise AI</h2>
            <span>Customer Intelligence</span>
          </div>
        </div>

        <div className="nav-heading">WORKSPACE</div>

        <nav>
          <button
            className={`nav-link ${page === 'dashboard' ? 'active' : ''}`}
            onClick={() => setPage('dashboard')}
          >
            ▦ Dashboard
          </button>

          <button
            className={`nav-link ${page === 'chat' ? 'active' : ''}`}
            onClick={() => setPage('chat')}
          >
            ◈ LLM Operations
          </button>

          <button
            className={`nav-link ${page === 'activity' ? 'active' : ''}`}
            onClick={() => setPage('activity')}
          >
            ◷ Usage History
          </button>
        </nav>

        <div className="sidebar-bottom">
          <div className="status-dot" />
          <span>Enterprise Platform</span>
          <small>Day 4 · Development</small>
        </div>
      </aside>

      <main className="main-content">
        {page === 'dashboard' && (
          <>
            <header className="topbar">
              <div>
                <div className="eyebrow">ENTERPRISE AI PLATFORM</div>
                <h1>Usage Dashboard</h1>
                <p>Monitor your LLM activity and token consumption.</p>
              </div>

              <button
                className="refresh-button"
                onClick={loadUsage}
                disabled={loading}
              >
                {loading ? 'Refreshing...' : '↻ Refresh'}
              </button>
            </header>

            {error && (
              <div className="error-banner">
                <strong>Unable to load usage data</strong>
                <p>{error}</p>
              </div>
            )}

            {loading && !usage ? (
              <div className="loading-panel">
                Loading usage information...
              </div>
            ) : (
              <>
                <section className="stats-grid">
                  <article className="stat-card primary-card">
                    <span className="stat-label">Total Tokens</span>
                    <strong>{formatNumber(summary.total_tokens)}</strong>
                    <span className="stat-note">
                      All recorded operations
                    </span>
                  </article>

                  <article className="stat-card">
                    <span className="stat-label">Total Operations</span>
                    <strong>
                      {formatNumber(summary.total_operations)}
                    </strong>
                    <span className="stat-note">Recorded LLM calls</span>
                  </article>

                  <article className="stat-card">
                    <span className="stat-label">Prompt Tokens</span>
                    <strong>{formatNumber(summary.prompt_tokens)}</strong>
                    <span className="stat-note">Input tokens</span>
                  </article>

                  <article className="stat-card">
                    <span className="stat-label">Completion Tokens</span>
                    <strong>
                      {formatNumber(summary.completion_tokens)}
                    </strong>
                    <span className="stat-note">Output tokens</span>
                  </article>
                </section>

                <section className="content-grid">
                  <article className="panel operations-panel">
                    <div className="panel-heading">
                      <div>
                        <h2>Usage by Operation</h2>
                        <p>Token consumption across LLM tasks</p>
                      </div>
                      <span className="panel-tag">LIVE DATA</span>
                    </div>

                    {operations.length === 0 ? (
                      <p className="empty-state">
                        No operation data available.
                      </p>
                    ) : (
                      <div className="operation-list">
                        {operations.map((item) => (
                          <div
                            className="operation-item"
                            key={item.operation}
                          >
                            <div className="operation-info">
                              <div>
                                <strong>
                                  {item.operation.replaceAll('_', ' ')}
                                </strong>
                                <span>{item.operations} calls</span>
                              </div>
                              <strong>
                                {formatNumber(item.total_tokens)}
                              </strong>
                            </div>

                            <div className="bar-track">
                              <div
                                className="bar-fill"
                                style={{
                                  width: `${
                                    (Number(item.total_tokens || 0) /
                                      maxTokens) *
                                    100
                                  }%`,
                                }}
                              />
                            </div>

                            <div className="operation-details">
                              <span>
                                Prompt: {formatNumber(item.prompt_tokens)}
                              </span>
                              <span>
                                Completion:{' '}
                                {formatNumber(item.completion_tokens)}
                              </span>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </article>

                  <article className="panel cost-panel">
                    <div className="panel-heading">
                      <div>
                        <h2>Cost Tracking</h2>
                        <p>API usage cost information</p>
                      </div>
                    </div>

                    <div className="cost-value">Not configured</div>

                    <p className="cost-description">
                      Cost is unavailable because verified NVIDIA API
                      pricing has not been configured. Token usage is
                      being recorded.
                    </p>

                    <div className="cost-footer">
                      <span className="status-dot" />
                      Actual token counts recorded
                    </div>
                  </article>
                </section>
              </>
            )}
          </>
        )}

        {page === 'chat' && (
          <section className="chat-page">
            <header className="topbar chat-topbar">
              <div>
                <div className="eyebrow">ENTERPRISE AI PLATFORM</div>
                <h1>LLM Operations</h1>
                <p>Ask questions using your enterprise knowledge base.</p>
              </div>

              <button
                className="refresh-button"
                onClick={startNewConversation}
                disabled={sending}
              >
                + New Conversation
              </button>
            </header>

            <div className="chat-panel">
              <div className="chat-heading">
                <div className="chat-avatar">AI</div>
                <div>
                  <h2>Enterprise AI Assistant</h2>
                  <p>
                    <span className="status-dot" />
                    Ready to assist
                  </p>
                </div>
              </div>

              <div className="chat-messages">
                {messages.length === 0 && (
                  <div className="chat-welcome">
                    <div className="welcome-icon">✦</div>
                    <h2>How can I help you today?</h2>
                    <p>
                      Ask a question about your company documents,
                      policies, or business information.
                    </p>

                    <button
                      className="suggestion-button"
                      onClick={() =>
                        setQuery(
                          'Search the company knowledge base for information about the employee leave policy.'
                        )
                      }
                    >
                      Search the employee leave policy
                    </button>
                  </div>
                )}

                {messages.map((message) => (
                  <div
                    className={`message-row ${
                      message.role === 'user'
                        ? 'user-message-row'
                        : 'assistant-message-row'
                    }`}
                    key={message.id}
                  >
                    {message.role === 'assistant' && (
                      <div className="message-avatar">AI</div>
                    )}

                    <div
                      className={`message-bubble ${
                        message.role === 'user'
                          ? 'user-bubble'
                          : 'assistant-bubble'
                      }`}
                    >
                      {message.content ||
                        (sending ? 'Thinking...' : '')}
                    </div>

                    {message.role === 'user' && (
                      <div className="user-avatar">You</div>
                    )}
                  </div>
                ))}

                {sending && (
                  <div className="typing-indicator">
                    Assistant is generating a response...
                  </div>
                )}
              </div>

              {chatError && (
                <div className="chat-error">
                  {chatError}
                </div>
              )}

              <form className="chat-input-area" onSubmit={sendMessage}>
                <textarea
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="Ask your question here..."
                  rows={2}
                  disabled={sending}
                  onKeyDown={(event) => {
                    if (
                      event.key === 'Enter' &&
                      !event.shiftKey
                    ) {
                      event.preventDefault()
                      event.currentTarget.form.requestSubmit()
                    }
                  }}
                />

                <button
                  type="submit"
                  className="send-button"
                  disabled={sending || !query.trim()}
                >
                  {sending ? 'Sending...' : 'Send'}
                </button>
              </form>

              <div className="chat-footnote">
                AI responses are generated from the connected enterprise
                knowledge base. Verify important information against
                official company documents.
              </div>
            </div>
          </section>
        )}

        {page === 'activity' && (
          <>
            <header className="topbar">
              <div>
                <div className="eyebrow">ENTERPRISE AI PLATFORM</div>
                <h1>Usage History</h1>
                <p>Review your recorded LLM operations and token usage.</p>
              </div>

              <button
                className="refresh-button"
                onClick={loadUsage}
                disabled={loading}
              >
                {loading ? 'Refreshing...' : '↻ Refresh'}
              </button>
            </header>

            {error && (
              <div className="error-banner">
                <strong>Unable to load usage data</strong>
                <p>{error}</p>
              </div>
            )}

            {loading && !usage ? (
              <div className="loading-panel">
                Loading usage history...
              </div>
            ) : (
              <section className="panel activity-panel">
                <div className="panel-heading">
                  <div>
                    <h2>Recent Usage Activity</h2>
                    <p>Latest recorded LLM operations</p>
                  </div>
                  <span className="record-count">
                    {records.length} records
                  </span>
                </div>

                <div className="table-wrapper">
                  <table>
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>Operation</th>
                        <th>Model</th>
                        <th>Prompt</th>
                        <th>Completion</th>
                        <th>Total</th>
                        <th>Source</th>
                        <th>Date</th>
                      </tr>
                    </thead>

                    <tbody>
                      {records.map((record) => (
                        <tr key={record.id}>
                          <td>#{record.id}</td>
                          <td className="operation-name">
                            {record.operation.replaceAll('_', ' ')}
                          </td>
                          <td className="model-name">{record.model}</td>
                          <td>{formatNumber(record.prompt_tokens)}</td>
                          <td>
                            {formatNumber(record.completion_tokens)}
                          </td>
                          <td className="total-cell">
                            {formatNumber(record.total_tokens)}
                          </td>
                          <td>
                            <span className="source-badge">
                              {record.usage_source}
                            </span>
                          </td>
                          <td className="date-cell">
                            {formatDate(record.created_at)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>

                  {records.length === 0 && (
                    <p className="empty-state">
                      No recent records found.
                    </p>
                  )}
                </div>
              </section>
            )}
          </>
        )}

        <footer className="page-footer">
          <span>
            Enterprise AI Customer Intelligence &amp; Operations Platform
          </span>
          <span>
            {lastUpdated
              ? `Last updated: ${lastUpdated.toLocaleTimeString('en-IN')}`
              : 'Waiting for data'}
          </span>
        </footer>
      </main>
    </div>
  )
}

export default App