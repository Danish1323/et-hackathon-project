import { useState } from 'react'
import axios from 'axios'
import './App.css'
import { UploadCloud, CheckCircle, AlertTriangle, Briefcase, IndianRupee, Activity, BookOpen, Brain } from 'lucide-react'

function formatExplanation(text) {
  if (!text) return ''
  return text
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/\\n/g, '<br/>')
    .replace(/\n/g, '<br/>')
}

function App() {
  const [file, setFile] = useState(null)
  const [loading, setLoading] = useState(false)
  const [results, setResults] = useState(null)
  const [error, setError] = useState('')

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0])
      setError('')
      setResults(null)
    }
  }

  const handleUpload = async () => {
    if (!file) {
      setError('Please select a file first.')
      return
    }

    setLoading(true)
    setError('')
    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await axios.post('http://127.0.0.1:8000/api/analyze', formData)
      setResults(response.data)
    } catch (err) {
      setError(err.response?.data?.detail || 'An error occurred during analysis.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="container">
      <header className="header">
        <h1>MSME Match AI</h1>
        <p>AI-Powered Ensemble Credit Matching</p>
      </header>

      <main className="main-content">
        {!results && (
          <div className="upload-card">
            <div className="upload-area">
              <UploadCloud size={48} className="upload-icon" />
              <h3>Upload Financial Document</h3>
              <p>Supported formats: PDF, CSV (Bank Statements)</p>
              
              <input 
                type="file" 
                id="file-upload" 
                onChange={handleFileChange}
                accept=".pdf,.csv" 
                disabled={loading}
              />
              <label htmlFor="file-upload" className="file-label">
                {file ? file.name : 'Select File'}
              </label>
            </div>
            
            <button 
              className="submit-btn" 
              onClick={handleUpload} 
              disabled={loading || !file}
            >
              {loading ? (
                <span className="loader-container">
                  <span className="spinner"></span> Running Ensemble AI...
                </span>
              ) : 'Analyze & Match Lenders'}
            </button>
            {error && <div className="error-message">{error}</div>}
          </div>
        )}

        {results && (
          <div className="results-container">
            <div className="header-actions">
               <h2>Analysis Complete</h2>
               <button className="reset-btn" onClick={() => { setResults(null); setFile(null); }}>Start Over</button>
            </div>

            <section className="profile-section">
              <h3>Borrower Profile</h3>
              <div className="profile-grid">
                <div className="stat-card">
                  <div className="stat-icon"><IndianRupee size={24}/></div>
                  <div className="stat-info">
                    <p className="stat-label">Estimated Monthly Income</p>
                    <p className="stat-value">₹{results.profile.monthly_income.toLocaleString()}</p>
                  </div>
                </div>
                
                <div className="stat-card">
                  <div className="stat-icon"><Briefcase size={24}/></div>
                  <div className="stat-info">
                    <p className="stat-label">Income Stability</p>
                    <p className="stat-value capitalize">{results.profile.income_stability}</p>
                  </div>
                </div>
                
                <div className="stat-card">
                  <div className="stat-info risk-info">
                    <p className="stat-label">Risk Flags Detected</p>
                    {results.profile.risk_flags.length > 0 ? (
                      <ul className="risk-list">
                        {results.profile.risk_flags.map((flag, i) => (
                           <li key={i}><AlertTriangle size={14} /> {flag}</li>
                        ))}
                      </ul>
                    ) : (
                      <p className="stat-value success"><CheckCircle size={16} /> No major risks</p>
                    )}
                  </div>
                </div>
              </div>
            </section>

            <section className="matches-section">
              <h3>All Lender Matches (Ranked)</h3>
              <div className="match-list">
                {results.matches.map((match, index) => (
                  <div key={index} className="match-card">
                    <div className="match-header">
                      <div className="match-rank">#{index + 1}</div>
                      <div>
                        <h4>{match.name}</h4>
                        <span className="interest-rate">Interest Rate: {match.interest_rate}</span>
                      </div>
                      <div className="match-score">
                        Final Score: <span>{match.match_score}/100</span>
                      </div>
                    </div>
                    
                    <div className="score-breakdown">
                      <div className="breakdown-item">
                        <BookOpen size={16} />
                        <div>
                          <span className="breakdown-label">Rules-Based</span>
                          <span className="breakdown-val">{match.rule_score}</span>
                        </div>
                      </div>
                      <div className="breakdown-item ml-item">
                        <Activity size={16} />
                        <div>
                          <span className="breakdown-label">ML (RAG Similarity)</span>
                          <span className="breakdown-val">{match.ml_score}</span>
                        </div>
                      </div>
                      <div className="breakdown-item llm-item">
                        <Brain size={16} />
                        <div>
                          <span className="breakdown-label">LLM Smart Assess</span>
                          <span className="breakdown-val">{match.llm_score}</span>
                        </div>
                      </div>
                    </div>

                    <div className="match-explanation">
                      <p><strong>AI Narrative:</strong></p>
                      <div dangerouslySetInnerHTML={{ __html: formatExplanation(match.explanation) }} />
                    </div>
                  </div>
                ))}
                
                {results.matches.length === 0 && (
                   <p className="no-matches">No suitable lenders found for this profile.</p>
                )}
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  )
}

export default App
