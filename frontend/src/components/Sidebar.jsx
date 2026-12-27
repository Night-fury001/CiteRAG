import { useRef, useState } from 'react';
import {
  BookOpenCheck, FileCode2, FileText, Github, Loader2, NotebookText,
  Trash2, UploadCloud,
} from 'lucide-react';

const KIND_ICON = {
  pdf: <FileText size={17} />,
  code: <FileCode2 size={17} />,
  note: <NotebookText size={17} />,
};
const KIND_LABEL = { pdf: 'PDF', code: 'Codebase', note: 'Notes' };

export default function Sidebar({
  sources, selectedIds, onToggleSource, onUpload, onIngestGithub,
  onDeleteSource, busy, health,
}) {
  const fileInput = useRef(null);
  const [repoUrl, setRepoUrl] = useState('');
  const [dragOver, setDragOver] = useState(false);

  const submitRepo = (e) => {
    e.preventDefault();
    if (repoUrl.trim()) {
      onIngestGithub(repoUrl.trim());
      setRepoUrl('');
    }
  };

  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark"><BookOpenCheck size={22} /></div>
        <div>
          <div className="brand-name">CiteRAG</div>
          <div className="brand-sub">Exact citations, verified</div>
        </div>
      </div>

      <div
        className={`dropzone ${dragOver ? 'drag-over' : ''}`}
        onClick={() => fileInput.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const file = e.dataTransfer.files[0];
          if (file) onUpload(file);
        }}
      >
        {busy ? <Loader2 size={22} className="spin" /> : <UploadCloud size={22} />}
        <div className="dropzone-title">Upload a source</div>
        <div className="dropzone-sub">PDF, ZIP codebase, Markdown or text · max 50 MB</div>
        <input
          ref={fileInput}
          type="file"
          accept=".pdf,.zip,.md,.txt"
          hidden
          onChange={(e) => {
            const file = e.target.files[0];
            if (file) onUpload(file);
            e.target.value = '';
          }}
        />
      </div>

      <form className="github-form" onSubmit={submitRepo}>
        <label><Github size={14} /> Index a GitHub repository</label>
        <div className="github-row">
          <input
            value={repoUrl}
            onChange={(e) => setRepoUrl(e.target.value)}
            placeholder="https://github.com/owner/repo"
          />
          <button type="submit" disabled={busy || !repoUrl.trim()}>Clone</button>
        </div>
      </form>

      <div className="sources-head">
        <span>Sources</span>
        <span className="sources-count">
          {selectedIds.length}/{sources.length} in scope
        </span>
      </div>
      <div className="sources">
        {sources.length === 0 && (
          <p className="sources-empty">No sources yet. Upload a PDF or codebase to begin.</p>
        )}
        {sources.map((source) => (
          <label key={source.source_id} className="source-row">
            <input
              type="checkbox"
              checked={selectedIds.includes(source.source_id)}
              onChange={() => onToggleSource(source.source_id)}
            />
            <span className={`source-icon kind-${source.kind}`}>
              {KIND_ICON[source.kind]}
            </span>
            <span className="source-meta">
              <span className="source-name" title={source.name}>{source.name}</span>
              <span className="source-detail">
                {KIND_LABEL[source.kind]} · {source.chunk_count} chunks indexed
              </span>
            </span>
            <button
              type="button"
              className="source-delete"
              title="Delete source"
              onClick={(e) => { e.preventDefault(); onDeleteSource(source.source_id); }}
            >
              <Trash2 size={15} />
            </button>
          </label>
        ))}
      </div>

      <div className="sidebar-foot">
        {health ? (
          <>
            <span className="dot-ok" />
            <span>
              {health.indexed_chunks} chunks · LLM: {health.llm_provider}
              <br />Embeddings: {health.embedding_model}
            </span>
          </>
        ) : (
          <span>Connecting to backend…</span>
        )}
      </div>
    </aside>
  );
}
