import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle, BadgeCheck, FileCode2, FileText, Loader2, SendHorizonal,
  ShieldCheck, Sparkles,
} from 'lucide-react';

function citationLabel(citation) {
  if (citation.kind === 'pdf') {
    return `${citation.source_name} · p. ${citation.page_number}`;
  }
  const lines = citation.start_line === citation.end_line
    ? `L${citation.start_line}`
    : `L${citation.start_line}–${citation.end_line}`;
  return `${citation.file_path} · ${lines}`;
}

function CitationPill({ citation, active, onClick }) {
  const Icon = citation.kind === 'pdf' ? FileText : FileCode2;
  return (
    <button
      type="button"
      data-testid="citation-pill"
      data-kind={citation.kind}
      className={`citation-pill status-${citation.status} ${active ? 'active' : ''}`}
      onClick={() => onClick(citation)}
      title={`“${citation.quote}”`}
    >
      <Icon size={13} />
      <span>{citationLabel(citation)}</span>
      <span className={`badge badge-${citation.status}`}>
        {citation.status === 'verified' && <BadgeCheck size={11} />}
        {citation.status}
      </span>
    </button>
  );
}

export default function ChatPanel({
  messages, onAsk, asking, activeCitation, onCitationClick, hasSources,
}) {
  const [question, setQuestion] = useState('');
  const scrollRef = useRef(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages, asking]);

  const submit = (e) => {
    e.preventDefault();
    if (question.trim() && !asking) {
      onAsk(question.trim());
      setQuestion('');
    }
  };

  return (
    <section className="chat">
      <header className="chat-head">
        <div>
          <h1>Ask your documents &amp; code</h1>
          <p>Every citation is resolved from stored metadata and verified against the source — the model never invents a page or line number.</p>
        </div>
        <div className="chat-head-badge"><ShieldCheck size={15} /> Verifier-checked</div>
      </header>

      <div className="chat-scroll" ref={scrollRef}>
        {messages.length === 0 && (
          <div className="empty-state">
            <Sparkles size={30} />
            <h2>{hasSources ? 'Sources indexed and ready' : 'Start by adding a source'}</h2>
            <p>
              {hasSources
                ? 'Ask a question about your PDF or codebase. Answers come back as claims with clickable, verified citation pills.'
                : 'Upload a technical PDF, a ZIP codebase, or clone a GitHub repository from the sidebar.'}
            </p>
          </div>
        )}

        {messages.map((message, i) => (
          <div key={i} className={`message ${message.role}`}>
            {message.role === 'user' ? (
              <div className="bubble user-bubble">{message.content}</div>
            ) : (
              <div className="bubble answer-bubble">
                {message.response.sufficient_evidence ? (
                  <>
                    {message.response.claims.map((claim, j) => (
                      <div key={j} className="claim">
                        <p>{claim.statement}</p>
                        <div className="citation-row">
                          {claim.citations.map((citation, k) => (
                            <CitationPill
                              key={k}
                              citation={citation}
                              active={activeCitation === citation}
                              onClick={onCitationClick}
                            />
                          ))}
                        </div>
                      </div>
                    ))}
                    <div className="answer-foot">
                      <ShieldCheck size={13} />
                      Grounded in {message.response.evidence_count} retrieved evidence chunks · click a citation to see the exact source
                    </div>
                  </>
                ) : (
                  <div className="refusal">
                    <AlertTriangle size={16} />
                    <span>{message.response.refusal_reason}</span>
                  </div>
                )}
              </div>
            )}
          </div>
        ))}

        {asking && (
          <div className="message assistant">
            <div className="bubble answer-bubble thinking">
              <Loader2 size={16} className="spin" /> Retrieving evidence and verifying citations…
            </div>
          </div>
        )}
      </div>

      <form className="ask-bar" onSubmit={submit}>
        <input
          data-testid="ask-input"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about your PDF or codebase…"
          disabled={!hasSources}
        />
        <button data-testid="ask-button" type="submit" disabled={!hasSources || asking || !question.trim()}>
          <SendHorizonal size={17} /> Ask
        </button>
      </form>
    </section>
  );
}
