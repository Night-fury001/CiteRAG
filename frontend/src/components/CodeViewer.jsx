import { useEffect, useRef, useState } from 'react';
import { BadgeCheck, FileCode2, Loader2, Quote, X } from 'lucide-react';
import { api } from '../api/client.js';

// Code viewer: fetches the source file lines and smooth-scrolls to the
// highlighted startLine..endLine range of the clicked citation.
export default function CodeViewer({ citation, onClose }) {
  const [file, setFile] = useState(null);
  const [error, setError] = useState('');
  const highlightRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    setFile(null);
    setError('');
    api.getFile(citation.source_id, citation.file_path)
      .then((data) => { if (!cancelled) setFile(data); })
      .catch((err) => { if (!cancelled) setError(err.message); });
    return () => { cancelled = true; };
  }, [citation]);

  useEffect(() => {
    highlightRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, [file]);

  return (
    <section className="viewer">
      <header className="viewer-head">
        <div className="viewer-title">
          <FileCode2 size={17} />
          <div>
            <div className="viewer-name">{citation.file_path}</div>
            <div className="viewer-sub">
              {citation.source_name} · lines {citation.start_line}–{citation.end_line} highlighted
            </div>
          </div>
        </div>
        <span className={`badge badge-${citation.status}`}>
          <BadgeCheck size={11} /> {citation.status}
        </span>
        <button className="viewer-close" onClick={onClose} title="Close viewer">
          <X size={17} />
        </button>
      </header>
      <div className="viewer-body code-body">
        {!file && !error && (
          <div className="viewer-loading"><Loader2 size={18} className="spin" /> Loading file…</div>
        )}
        {error && <div className="viewer-loading error">{error}</div>}
        {file && (
          <pre className="code-lines">
            {file.lines.map((line, i) => {
              const lineNo = i + 1;
              const highlighted = lineNo >= citation.start_line && lineNo <= citation.end_line;
              return (
                <div
                  key={lineNo}
                  ref={highlighted && lineNo === citation.start_line ? highlightRef : null}
                  className={`code-line ${highlighted ? 'highlighted' : ''}`}
                >
                  <span className="line-no">{lineNo}</span>
                  <code>{line || ' '}</code>
                </div>
              );
            })}
          </pre>
        )}
      </div>
      <footer className="viewer-quote">
        <Quote size={14} />
        <span>“{citation.quote.split('\n')[0]}”</span>
      </footer>
    </section>
  );
}
