
import { useCallback, useEffect, useState } from 'react'
import './App.css'
import MLPredictions from './MLPredictions'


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

async function getErrorMessage(response) {
  try {
    const data = await response.json()

    if (Array.isArray(data.detail)) {
      return data.detail
        .map((item) => item.msg || JSON.stringify(item))
        .join('; ')
    }

    return data.detail || data.message || `HTTP ${response.status}`
  } catch {
    return `HTTP ${response.status}`
  }
}

function App() {
  const [page, setPage] = useState('dashboard')

  // Authentication state
  const [accessToken, setAccessToken] = useState(
    () => localStorage.getItem('access_token') || ''
  )
  const [loginEmail, setLoginEmail] = useState('')
  const [loginPassword, setLoginPassword] = useState('')
  const [loginError, setLoginError] = useState('')
  const [loginLoading, setLoginLoading] = useState(false)

  // Dashboard state
  const [usage, setUsage] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [lastUpdated, setLastUpdated] = useState(null)

  // RAG chat state
  const [query, setQuery] = useState('')
  const [messages, setMessages] = useState([])
  const [conversationId, setConversationId] = useState(null)
  const [sending, setSending] = useState(false)
  const [chatError, setChatError] = useState('')

  // AI Agent state
  const [agentQuery, setAgentQuery] = useState('')
  const [agentRuns, setAgentRuns] = useState([])
  const [agentConversationId, setAgentConversationId] = useState(null)
  const [agentConversations, setAgentConversations] = useState([])
  const [agentConversationsLoading, setAgentConversationsLoading] = useState(false)
  const [agentHistoryLoading, setAgentHistoryLoading] = useState(false)
  const [agentSending, setAgentSending] = useState(false)
  const [agentError, setAgentError] = useState('')
  const [approvalNote, setApprovalNote] = useState('')
  const [processingApproval, setProcessingApproval] = useState(false)
  const [approvalMessage, setApprovalMessage] = useState('')

  // Authentication headers for protected endpoints
  const authHeaders = {
    Authorization: `Bearer ${accessToken}`,
  }

  // Login
  const handleLogin = async (event) => {
    event.preventDefault()

    setLoginError('')
    setLoginLoading(true)

    try {
      const formData = new URLSearchParams()
      formData.append('username', loginEmail.trim())
      formData.append('password', loginPassword)

      const response = await fetch(`${API_URL}/auth/login`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/x-www-form-urlencoded',
        },
        body: formData.toString(),
      })

      if (!response.ok) {
        throw new Error(await getErrorMessage(response))
      }

      const data = await response.json()

      localStorage.setItem('access_token', data.access_token)
      setAccessToken(data.access_token)
      setLoginPassword('')
      setLoginError('')
      setPage('agent')
    } catch (err) {
      setLoginError(err.message)
    } finally {
      setLoginLoading(false)
    }
  }

  // Logout
  const handleLogout = () => {
    localStorage.removeItem('access_token')
    setAccessToken('')
    setLoginEmail('')
    setLoginPassword('')
    setLoginError('')
    setAgentConversationId(null)
    setAgentConversations([])
    setAgentRuns([])
    setAgentQuery('')
    setPage('dashboard')
  }


  // Dashboard usage
  const loadUsage = useCallback(async () => {
    if (!accessToken) {
      setUsage(null)
      return
    }

    setLoading(true)
    setError('')

    try {
      const response = await fetch(`${API_URL}/usage`, {
        headers: {
          Authorization: `Bearer ${accessToken}`,
        },
      })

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
  }, [accessToken])

  useEffect(() => {
    loadUsage()
  }, [loadUsage])

  // RAG chat functions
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
          Authorization: `Bearer ${accessToken}`,

        },
        body: JSON.stringify({
          query: userQuery,
          conversation_id: conversationId,
        }),
      })

      if (!response.ok) {
        throw new Error(await getErrorMessage(response))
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

  // AI Agent functions
  const loadAgentConversations = useCallback(async () => {
  if (!accessToken) return

  setAgentConversationsLoading(true)

  try {
    const response = await fetch(
      `${API_URL}/agent/conversations`,
      {
        headers: {
          Authorization: `Bearer ${accessToken}`,
        },
      }
    )

    if (!response.ok) {
      throw new Error(await getErrorMessage(response))
    }

    const data = await response.json()
    setAgentConversations(data.conversations || [])
  } catch (err) {
    setAgentError(err.message)
  } finally {
    setAgentConversationsLoading(false)
  }
}, [accessToken])

  const loadAgentConversation = async (conversationId) => {
    if (!conversationId || agentSending || processingApproval) return

    setAgentHistoryLoading(true)
    setAgentError('')
    setApprovalMessage('')
    setApprovalNote('')

    try {
      const response = await fetch(
        `${API_URL}/conversations/${encodeURIComponent(conversationId)}`,
       {
        headers: {
          Authorization: `Bearer ${accessToken}`,
       },
      }
      )

      if (!response.ok) {
        throw new Error(await getErrorMessage(response))
      }

      const data = await response.json()
      const savedMessages = data.messages || []
      const restoredRuns = []
      let pendingUserMessage = null

      savedMessages.forEach((message, index) => {
        if (message.role === 'user') {
          pendingUserMessage = message
        } else if (
          message.role === 'assistant' &&
          pendingUserMessage
        ) {
          restoredRuns.push({
            id: `${conversationId}-${index}`,
            query: pendingUserMessage.content,
            answer: message.content,
            status: 'completed',
            createdAt: message.created_at,
          })

          pendingUserMessage = null
        }
      })

      if (pendingUserMessage) {
        restoredRuns.push({
          id: `${conversationId}-unfinished`,
          query: pendingUserMessage.content,
          answer: 'No final assistant response was saved for this task.',
          status: 'completed',
          createdAt: pendingUserMessage.created_at,
        })
      }

      setAgentConversationId(conversationId)
      setAgentRuns(restoredRuns)
      setAgentQuery('')
    } catch (err) {
      setAgentError(err.message)
    } finally {
      setAgentHistoryLoading(false)
    }
  }

  const runAgent = async (event) => {
    event.preventDefault()

    const userQuery = agentQuery.trim()

    if (userQuery.length < 3 || agentSending) return

    setAgentQuery('')
    setAgentError('')
    setApprovalMessage('')
    setApprovalNote('')
    setAgentSending(true)

    const temporaryId = `temp-${Date.now()}`

    setAgentRuns((previous) => [
      {
        id: temporaryId,
        query: userQuery,
        status: 'running',
        answer: '',
        createdAt: new Date().toISOString(),
      },
      ...previous,
    ])

    try {
      const response = await fetch(`${API_URL}/agent/run`, {
        method: 'POST',
        headers: {
          ...authHeaders,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          query: userQuery,
          conversation_id: agentConversationId,
        }),
      })

      if (!response.ok) {
        throw new Error(await getErrorMessage(response))
      }

      const data = await response.json()

      if (data.conversation_id) {
        setAgentConversationId(data.conversation_id)
      }

      setAgentRuns((previous) =>
        previous.map((run) =>
          run.id === temporaryId
            ? {
                ...data,
                id: data.run_id || temporaryId,
                query: userQuery,
                createdAt: new Date().toISOString(),
              }
            : run
        )
      )

      await loadAgentConversations()
      loadUsage()
    } catch (err) {
      setAgentError(err.message)

      setAgentRuns((previous) =>
        previous.map((run) =>
          run.id === temporaryId
            ? {
                ...run,
                status: 'failed',
                answer: err.message,
              }
            : run
        )
      )
    } finally {
      setAgentSending(false)
    }
  }

  const processApproval = async (actionId, approved) => {
    if (!actionId || processingApproval) return

    setProcessingApproval(true)
    setAgentError('')
    setApprovalMessage('')

    try {
      const response = await fetch(
        `${API_URL}/agent/approve/${encodeURIComponent(actionId)}`,
        {
          method: 'POST',
          headers: {
            ...authHeaders,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            approved,
            decision_note: approvalNote.trim() || null,
          }),
        }
      )

      if (!response.ok) {
        throw new Error(await getErrorMessage(response))
      }

      const data = await response.json()

      setAgentRuns((previous) =>
        previous.map((run) =>
          run.action_id === actionId
            ? {
                ...run,
                status: data.status,
                approvalResult: data,
              }
            : run
        )
      )

      setApprovalMessage(
        data.message ||
          (approved
            ? 'The action was approved.'
            : 'The action was rejected.')
      )

      setApprovalNote('')
      loadUsage()
    } catch (err) {
      setAgentError(err.message)
    } finally {
      setProcessingApproval(false)
    }
  }

  const startNewAgentSession = () => {
    if (agentSending || processingApproval) return

    setAgentConversationId(null)
    setAgentRuns([])
    setAgentQuery('')
    setAgentError('')
    setApprovalMessage('')
    setApprovalNote('')
  }

  useEffect(() => {
    if (page === 'agent' && accessToken) {
      loadAgentConversations()
    }
  }, [page, accessToken, loadAgentConversations])

  // Dashboard data
  const summary = usage?.summary || {}
  const operations = usage?.by_operation || []
  const records = usage?.recent_records || []

  const maxTokens = Math.max(
    ...operations.map((item) => Number(item.total_tokens || 0)),
    1
  )

  // Login screen
  if (!accessToken) {
    return (
      <div className="login-page">
        <div className="login-card">
          <div className="brand-icon">AI</div>
          <div className="eyebrow">ENTERPRISE AI PLATFORM</div>
          <h1>Welcome back</h1>
          <p>Sign in to access your enterprise AI workspace.</p>

          <form onSubmit={handleLogin}>
            <label htmlFor="login-email">Email address</label>
            <input
              id="login-email"
              type="email"
              value={loginEmail}
              onChange={(event) => setLoginEmail(event.target.value)}
              placeholder="Enter your email"
              autoComplete="username"
              required
            />

            <label htmlFor="login-password">Password</label>
            <input
              id="login-password"
              type="password"
              value={loginPassword}
              onChange={(event) => setLoginPassword(event.target.value)}
              placeholder="Enter your password"
              autoComplete="current-password"
              required
            />

            {loginError && (
              <div className="error-banner">
                {loginError}
              </div>
            )}

            <button type="submit" disabled={loginLoading}>
              {loginLoading ? 'Signing in...' : 'Sign In'}
            </button>
          </form>
        </div>
      </div>
    )
  }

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
            className={`nav-link ${page === 'agent' ? 'active' : ''}`}
            onClick={() => setPage('agent')}
          >
            ✧ AI Agent Workspace
          </button>

          <button
            type="button"
            className={`nav-link ${page === 'activity' ? 'active' : ''}`}
            onClick={() => setPage('activity')}
          >
            ◷ Usage History
          </button>  
            <button
              type="button"
              className={`nav-link ${page === 'ml' ? 'active' : ''}`}
              onClick={() => setPage('ml')}
             >
              ◉ ML Predictions
          
          </button>
        </nav>

        <div className="sidebar-bottom">
          <div className="status-dot" />
          <span>Enterprise Platform</span>
          <small>Day 4 · Development</small>

          <button
            type="button"
            className="logout-button"
            onClick={handleLogout}
          >
            Sign Out
          </button>
        </div>
      </aside>

      <main className="main-content">
        {/* DASHBOARD */}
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
                    <strong>{formatNumber(summary.total_operations)}</strong>
                    <span className="stat-note">Recorded LLM calls</span>
                  </article>

                  <article className="stat-card">
                    <span className="stat-label">Prompt Tokens</span>
                    <strong>{formatNumber(summary.prompt_tokens)}</strong>
                    <span className="stat-note">Input tokens</span>
                  </article>

                  <article className="stat-card">
                    <span className="stat-label">Completion Tokens</span>
                    <strong>{formatNumber(summary.completion_tokens)}</strong>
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
                                Completion: {formatNumber(item.completion_tokens)}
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

        {/* RAG CHAT */}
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
                      {message.content || (sending ? 'Thinking...' : '')}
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
                <div className="chat-error">{chatError}</div>
              )}

              <form className="chat-input-area" onSubmit={sendMessage}>
                <textarea
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="Ask your question here..."
                  rows={2}
                  disabled={sending}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' && !event.shiftKey) {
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

        {/* AI AGENT WORKSPACE */}
        {page === 'agent' && (
          <section className="agent-page">
            <header className="topbar">
              <div>
                <div className="eyebrow">ENTERPRISE AI PLATFORM</div>
                <h1>AI Agent Workspace</h1>
                <p>
                  Execute tasks using your ReAct agent and registered tools.
                </p>
              </div>

              <button
                className="refresh-button"
                onClick={startNewAgentSession}
                disabled={agentSending || processingApproval}
              >
                + New Session
              </button>
            </header>

            <section className="agent-intro panel">
              <div className="agent-intro-icon">AI</div>
              <div>
                <h2>Enterprise ReAct Agent</h2>
                <p>
                  The agent can search documents, predict churn, classify
                  tickets, analyze documents, calculate values, and prepare
                  email drafts.
                </p>
                <div className="agent-tool-list">
                  <span>Document Search</span>
                  <span>Churn Prediction</span>
                  <span>Ticket Classification</span>
                  <span>Document Analysis</span>
                  <span>Calculator</span>
                  <span>Email Drafting</span>
                </div>
              </div>
            </section>

            <section className="panel agent-conversations-panel">
              <div className="agent-section-heading">
                <div>
                  <h2>Saved Conversations</h2>
                  <p>Continue a previous agent session.</p>
                </div>

                <button
                  type="button"
                  className="refresh-button"
                  onClick={loadAgentConversations}
                  disabled={agentConversationsLoading}
                >
                  {agentConversationsLoading ? 'Loading...' : 'Refresh'}
                </button>
              </div>

              <button
                type="button"
                className={`agent-history-button ${
                  !agentConversationId ? 'selected' : ''
                }`}
                onClick={startNewAgentSession}
                disabled={agentSending || processingApproval}
              >
                + Start a new conversation
              </button>

              {agentConversations.length === 0 ? (
                <p className="agent-history-empty">
                  No saved conversations yet. Submit a task to create one.
                </p>
              ) : (
                <div className="agent-conversation-list">
                  {agentConversations.map((conversation) => (
                    <button
                      type="button"
                      key={conversation.conversation_id}
                      className={`agent-history-button ${
                        agentConversationId === conversation.conversation_id
                          ? 'selected'
                          : ''
                      }`}
                      onClick={() =>
                        loadAgentConversation(conversation.conversation_id)
                      }
                      disabled={
                        agentSending ||
                        processingApproval ||
                        agentHistoryLoading
                      }
                    >
                      <strong>
                        {conversation.title || 'Untitled conversation'}
                      </strong>
                      <span>{conversation.total_messages} messages</span>
                      <small>{formatDate(conversation.updated_at)}</small>
                    </button>
                  ))}
                </div>
              )}

              {agentHistoryLoading && (
                <p className="agent-history-empty">
                  Loading conversation...
                </p>
              )}
            </section>

            {agentError && (
              <div className="error-banner agent-error">
                <strong>Agent operation failed</strong>
                <p>{agentError}</p>
              </div>
            )}

            {approvalMessage && (
              <div className="agent-success-message">
                {approvalMessage}
              </div>
            )}

            <section className="panel agent-compose-panel">
              <div className="panel-heading">
                <div>
                  <h2>Give your agent a task</h2>
                  <p>Describe what you want the agent to accomplish.</p>
                </div>
                <span className="panel-tag">REACT AGENT</span>
              </div>

              <form onSubmit={runAgent}>
                <textarea
                  className="agent-textarea"
                  value={agentQuery}
                  onChange={(event) => setAgentQuery(event.target.value)}
                  placeholder="Example: Calculate 100 + 200 * 2"
                  rows={4}
                  maxLength={2000}
                  disabled={agentSending}
                />

                <div className="agent-compose-footer">
                  <span>{agentQuery.length}/2000 characters</span>
                  <button
                    type="submit"
                    className="send-button"
                    disabled={agentSending || agentQuery.trim().length < 3}
                  >
                    {agentSending ? 'Agent is working...' : 'Run Agent'}
                  </button>
                </div>
              </form>

              <div className="agent-suggestions">
                <span>Try an example:</span>
                <button
                  type="button"
                  onClick={() => setAgentQuery('Calculate 100 + 200 * 2')}
                  disabled={agentSending}
                >
                  Calculator
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setAgentQuery(
                      'Classify this ticket: I was charged twice for my subscription.'
                    )
                  }
                  disabled={agentSending}
                >
                  Ticket classification
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setAgentQuery(
                      'Search the company documents for the employee leave policy.'
                    )
                  }
                  disabled={agentSending}
                >
                  Document search
                </button>
              </div>
            </section>

            <section className="agent-results-section">
              <div className="agent-section-heading">
                <div>
                  <h2>Agent Execution History</h2>
                  <p>Results from this browser session</p>
                </div>
                <span className="record-count">
                  {agentRuns.length} runs
                </span>
              </div>

              {agentRuns.length === 0 ? (
                <div className="panel agent-empty-state">
                  <div className="welcome-icon">✦</div>
                  <h3>No agent runs yet</h3>
                  <p>
                    Submit a task above to see the agent's execution
                    results and approval requests here.
                  </p>
                </div>
              ) : (
                <div className="agent-run-list">
                  {agentRuns.map((run) => (
                    <article className="panel agent-run-card" key={run.id}>
                      <div className="agent-run-header">
                        <div>
                          <span className="agent-run-label">YOUR TASK</span>
                          <h3>{run.query}</h3>
                        </div>

                        <span className={`agent-status status-${run.status}`}>
                          {run.status?.replaceAll('_', ' ')}
                        </span>
                      </div>

                      {run.status === 'running' && (
                        <div className="agent-running-message">
                          Agent is processing your task...
                        </div>
                      )}

                      {run.status === 'completed' && (
                        <div className="agent-answer-block">
                          <span className="agent-run-label">AGENT ANSWER</span>
                          <p>{run.answer || 'No answer returned.'}</p>
                        </div>
                      )}

                      {run.status === 'failed' && (
                        <div className="agent-failure-block">
                          <strong>Execution failed</strong>
                          <p>{run.answer || run.error || 'Unknown error'}</p>
                        </div>
                      )}

                      {run.status === 'iteration_limit' && (
                        <div className="agent-answer-block">
                          <span className="agent-run-label">
                            ITERATION LIMIT REACHED
                          </span>
                          <p>
                            {run.answer || 'The agent reached its iteration limit.'}
                          </p>
                        </div>
                      )}

                      {run.status === 'pending_approval' && (
                        <div className="approval-card">
                          <div className="approval-heading">
                            <span className="approval-icon">!</span>
                            <div>
                              <h3>Human approval required</h3>
                              <p>
                                The agent wants to perform an action that
                                requires your approval.
                              </p>
                            </div>
                          </div>

                          <div className="approval-id">
                            <span>Action ID</span>
                            <code>{run.action_id}</code>
                          </div>

                          <label className="approval-note-label">
                            Decision note (optional)
                          </label>
                          <textarea
                            className="approval-note-input"
                            value={approvalNote}
                            onChange={(event) =>
                              setApprovalNote(event.target.value)
                            }
                            placeholder="Enter a reason for your decision..."
                            rows={2}
                            disabled={processingApproval}
                          />

                          <div className="approval-actions">
                            <button
                              type="button"
                              className="approve-button"
                              onClick={() =>
                                processApproval(run.action_id, true)
                              }
                              disabled={processingApproval}
                            >
                              {processingApproval ? 'Processing...' : 'Approve'}
                            </button>

                            <button
                              type="button"
                              className="reject-button"
                              onClick={() =>
                                processApproval(run.action_id, false)
                              }
                              disabled={processingApproval}
                            >
                              {processingApproval ? 'Processing...' : 'Reject'}
                            </button>
                          </div>

                          <p className="approval-footnote">
                            Approval executes the requested tool action.
                            Rejection prevents it from being executed.
                          </p>
                        </div>
                      )}

                      {run.approvalResult && (
                        <div className="approval-result">
                          <strong>
                            Approval result: {run.approvalResult.status}
                          </strong>
                          <p>{run.approvalResult.message}</p>

                          {run.approvalResult.tool_result && (
                            <pre>
                              {JSON.stringify(
                                run.approvalResult.tool_result,
                                null,
                                2
                              )}
                            </pre>
                          )}
                        </div>
                      )}

                      <div className="agent-run-metadata">
                        {run.run_id && (
                          <span>
                            Run ID: <code>{run.run_id}</code>
                          </span>
                        )}
                        {run.iterations !== undefined && (
                          <span>Iterations: {run.iterations}</span>
                        )}
                        {run.total_tokens !== undefined && (
                          <span>
                            Tokens: {formatNumber(run.total_tokens)}
                          </span>
                        )}
                        <span>{formatDate(run.createdAt)}</span>
                      </div>
                    </article>
                  ))}
                </div>
              )}
            </section>
          </section>
        )}
           {/* MACHINE LEARNING PREDICTIONS */}
        {page === 'ml' && (
          <MLPredictions
            apiUrl={API_URL}
            accessToken={accessToken}
          />
        )}
        {/* USAGE HISTORY */}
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
                          <td>{formatNumber(record.completion_tokens)}</td>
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
