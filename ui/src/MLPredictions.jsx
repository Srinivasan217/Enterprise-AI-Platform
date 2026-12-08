
import { useState } from 'react'

const initialChurnForm = {
  age: '35',
  country: '',
  region: '',
  subscription_type: 'Monthly',
  monthly_spend: '50',
  signup_date: '',
}

function formatPercent(value) {
  const number = Number(value)
  return Number.isFinite(number) ? `${(number * 100).toFixed(2)}%` : '—'
}

async function readApiResponse(response) {
  const data = await response.json().catch(() => ({}))

  if (!response.ok) {
    const detail = data.detail
    const message = typeof detail === 'string'
      ? detail
      : Array.isArray(detail)
        ? detail.map((item) => item.msg).join(', ')
        : 'The prediction request failed.'

    throw new Error(message)
  }

  return data
}

function ResultCard({ title, value, detail, accent = 'indigo' }) {
  return (
    <div className={`ml-result-card ml-accent-${accent}`}>
      <div className="ml-result-label">{title}</div>
      <div className="ml-result-value">{value}</div>
      {detail && <div className="ml-result-detail">{detail}</div>}
    </div>
  )
}

function ChurnPrediction({ apiUrl, accessToken }) {
  const [form, setForm] = useState(initialChurnForm)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const updateField = (event) => {
    const { name, value } = event.target
    setForm((current) => ({ ...current, [name]: value }))
  }

  const submitPrediction = async (event) => {
    event.preventDefault()
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch(`${apiUrl}/predict/churn`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${accessToken}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          age: Number(form.age),
          country: form.country.trim(),
          region: form.region.trim(),
          subscription_type: form.subscription_type.trim(),
          monthly_spend: Number(form.monthly_spend),
          signup_date: form.signup_date,
        }),
      })

      const data = await readApiResponse(response)
      setResult(data)
    } catch (err) {
      setError(err.message || 'Unable to complete churn prediction.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <section className="ml-panel">
      <div className="ml-panel-heading">
        <div>
          <div className="ml-eyebrow">CUSTOMER ANALYTICS</div>
          <h2>Customer Churn Prediction</h2>
          <p>Estimate the likelihood that a customer will leave the service.</p>
        </div>
        <span className="ml-model-tag">Logistic Regression</span>
      </div>

      <form className="ml-form" onSubmit={submitPrediction}>
        <div className="ml-form-grid">
          <label className="ml-field">
            <span>Customer age</span>
            <input
              type="number"
              name="age"
              min="0"
              max="120"
              step="1"
              required
              value={form.age}
              onChange={updateField}
            />
          </label>

          <label className="ml-field">
            <span>Country</span>
            <input
              type="text"
              name="country"
              maxLength="100"
              required
              placeholder="e.g. India"
              value={form.country}
              onChange={updateField}
            />
          </label>

          <label className="ml-field">
            <span>Region</span>
            <input
              type="text"
              name="region"
              maxLength="100"
              required
              placeholder="e.g. South"
              value={form.region}
              onChange={updateField}
            />
          </label>

          <label className="ml-field">
            <span>Subscription type</span>
            <input
              type="text"
              name="subscription_type"
              maxLength="100"
              required
              placeholder="e.g. Monthly"
              value={form.subscription_type}
              onChange={updateField}
            />
          </label>

          <label className="ml-field">
            <span>Monthly spend</span>
            <input
              type="number"
              name="monthly_spend"
              min="0"
              step="any"
              required
              value={form.monthly_spend}
              onChange={updateField}
            />
          </label>

          <label className="ml-field">
            <span>Signup date</span>
            <input
              type="date"
              name="signup_date"
              required
              value={form.signup_date}
              onChange={updateField}
            />
          </label>
        </div>

        <button className="ml-submit-button" type="submit" disabled={loading}>
          {loading ? 'Analyzing customer...' : 'Predict Customer Churn'}
        </button>
      </form>

      {error && <div className="ml-error" role="alert">{error}</div>}

      {result && (
        <div className="ml-result-section" aria-live="polite">
          <div className="ml-result-heading">
            <h3>Prediction Result</h3>
            <span className={`ml-status ${result.prediction === 1 ? 'ml-status-risk' : 'ml-status-safe'}`}>
              {result.prediction_label}
            </span>
          </div>

          <div className="ml-result-grid">
            <ResultCard
              title="Churn probability"
              value={formatPercent(result.churn_probability)}
              detail="Estimated likelihood of churn"
              accent="rose"
            />
            <ResultCard
              title="No-churn probability"
              value={formatPercent(result.no_churn_probability)}
              detail="Estimated likelihood of retention"
              accent="emerald"
            />
            <ResultCard
              title="Customer tenure"
              value={`${result.tenure_days ?? '—'} days`}
              detail="Calculated from signup date"
              accent="sky"
            />
          </div>

          <div className="ml-result-meta">
            <div><strong>Model:</strong> {result.model_name || 'Not specified'}</div>
            <div><strong>Training reference date:</strong> {result.training_reference_date || 'Not specified'}</div>
            {Array.isArray(result.features_used) && (
              <div><strong>Features used:</strong> {result.features_used.join(', ') || 'Not specified'}</div>
            )}
          </div>

          {result.warning && (
            <div className="ml-warning" role="note">
              <strong>Model limitation:</strong> {result.warning}
              {Array.isArray(result.unavailable_training_features) &&
                result.unavailable_training_features.length > 0 && (
                  <div className="ml-unavailable">
                    Unavailable training features: {result.unavailable_training_features.join(', ')}
                  </div>
                )}
            </div>
          )}
        </div>
      )}
    </section>
  )
}

function TicketClassification({ apiUrl, accessToken }) {
  const [ticketText, setTicketText] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const submitPrediction = async (event) => {
    event.preventDefault()
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch(`${apiUrl}/predict/ticket`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${accessToken}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          ticket_text: ticketText.trim(),
        }),
      })

      const data = await readApiResponse(response)
      setResult(data)
    } catch (err) {
      setError(err.message || 'Unable to classify this ticket.')
    } finally {
      setLoading(false)
    }
  }

  const probabilities = result?.probabilities
    ? Object.entries(result.probabilities).sort((a, b) => Number(b[1]) - Number(a[1]))
    : []

  return (
    <section className="ml-panel">
      <div className="ml-panel-heading">
        <div>
          <div className="ml-eyebrow">SUPPORT AUTOMATION</div>
          <h2>Support Ticket Classification</h2>
          <p>Identify the most likely category of a customer support request.</p>
        </div>
        <span className="ml-model-tag">TF-IDF + Logistic Regression</span>
      </div>

      <form className="ml-form" onSubmit={submitPrediction}>
        <label className="ml-field">
          <span>Support ticket description</span>
          <textarea
            rows="5"
            minLength="5"
            maxLength="5000"
            required
            placeholder="Example: I was charged twice for my monthly subscription..."
            value={ticketText}
            onChange={(event) => setTicketText(event.target.value)}
          />
          <small>{ticketText.length} / 5000 characters</small>
        </label>

        <button
          className="ml-submit-button"
          type="submit"
          disabled={loading || ticketText.trim().length < 5}
        >
          {loading ? 'Classifying ticket...' : 'Classify Support Ticket'}
        </button>
      </form>

      {error && <div className="ml-error" role="alert">{error}</div>}

      {result && (
        <div className="ml-result-section" aria-live="polite">
          <h3>Classification Result</h3>

          <div className="ml-result-grid">
            <ResultCard
              title="Predicted category"
              value={result.predicted_category || 'Unknown'}
              detail="Most likely ticket category"
              accent="indigo"
            />
            <ResultCard
              title="Confidence"
              value={formatPercent(result.confidence)}
              detail="Model confidence for this prediction"
              accent="emerald"
            />
          </div>

          <div className="ml-result-meta">
            <strong>Model:</strong> {result.model_name || 'Not specified'}
          </div>

          {probabilities.length > 0 && (
            <div className="ml-probabilities">
              <h4>Category probabilities</h4>
              {probabilities.map(([category, probability]) => (
                <div className="ml-probability-row" key={category}>
                  <div className="ml-probability-label">
                    <span>{category}</span>
                    <strong>{formatPercent(probability)}</strong>
                  </div>
                  <div className="ml-progress-track">
                    <div
                      className="ml-progress-fill"
                      style={{
                        width: `${Math.max(0, Math.min(100, Number(probability) * 100))}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  )
}

export default function MLPredictions({ apiUrl, accessToken }) {
  return (
    <div className="ml-page">
      <header className="topbar">
        <div>
          <div className="ml-eyebrow">ENTERPRISE AI PLATFORM</div>
          <h1>ML Predictions</h1>
          <p>Run customer churn predictions and support ticket classification.</p>
        </div>
      </header>

      <div className="ml-page-content">
        <ChurnPrediction apiUrl={apiUrl} accessToken={accessToken} />
        <TicketClassification apiUrl={apiUrl} accessToken={accessToken} />
      </div>

      <p className="ml-disclaimer">
        Predictions are model estimates, not guarantees. Review the model limitations
        and supporting business context before making decisions.
      </p>
    </div>
  )
}
