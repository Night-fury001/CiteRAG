import { useCallback, useEffect, useState } from 'react';
import { api } from './api/client.js';
import Sidebar from './components/Sidebar.jsx';
import ChatPanel from './components/ChatPanel.jsx';
import PdfViewer from './components/PdfViewer.jsx';
import CodeViewer from './components/CodeViewer.jsx';

// Root state: sources, selectedIds scope, chat history, viewerState,
// activeCitation.
export default function App() {
  const [sources, setSources] = useState([]);
  const [selectedIds, setSelectedIds] = useState([]);
  const [messages, setMessages] = useState([]);
  const [viewerState, setViewerState] = useState(null); // {type: 'pdf'|'code'}
  const [activeCitation, setActiveCitation] = useState(null);
  const [busy, setBusy] = useState(false);
  const [asking, setAsking] = useState(false);
  const [health, setHealth] = useState(null);
  const [toast, setToast] = useState('');

  const refresh = useCallback(async () => {
    const [sourceList, healthInfo] = await Promise.all([
      api.listSources(), api.health(),
    ]);
    setSources(sourceList);
    setHealth(healthInfo);
    setSelectedIds((prev) => {
      const valid = prev.filter((id) => sourceList.some((s) => s.source_id === id));
      return valid.length ? valid : sourceList.map((s) => s.source_id);
    });
  }, []);

  useEffect(() => {
    refresh().catch((err) => setToast(err.message));
  }, [refresh]);

  useEffect(() => {
    if (!toast) return undefined;
    const timer = setTimeout(() => setToast(''), 4500);
    return () => clearTimeout(timer);
  }, [toast]);

  const toggleSource = (sourceId) =>
    setSelectedIds((prev) =>
      prev.includes(sourceId)
        ? prev.filter((id) => id !== sourceId)
        : [...prev, sourceId]);

  const handleUpload = async (file) => {
    setBusy(true);
    try {
      const summary = await api.ingestFile(file);
      await refresh();
      setSelectedIds((prev) => [...new Set([...prev, summary.source_id])]);
      setToast(`Indexed ${summary.name} — ${summary.chunk_count} chunks`);
    } catch (err) {
      setToast(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleIngestGithub = async (repoUrl) => {
    setBusy(true);
    try {
      const summary = await api.ingestGithub(repoUrl);
      await refresh();
      setSelectedIds((prev) => [...new Set([...prev, summary.source_id])]);
      setToast(`Indexed ${summary.name} — ${summary.chunk_count} chunks`);
    } catch (err) {
      setToast(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteSource = async (sourceId) => {
    try {
      await api.deleteSource(sourceId);
      setActiveCitation(null);
      setViewerState(null);
      await refresh();
    } catch (err) {
      setToast(err.message);
    }
  };

  const handleAsk = async (question) => {
    setMessages((prev) => [...prev, { role: 'user', content: question }]);
    setAsking(true);
    try {
      const history = messages
        .filter((m) => m.role === 'user')
        .map((m) => ({ role: 'user', content: m.content }));
      const response = await api.chat(question, selectedIds, history);
      setMessages((prev) => [...prev, { role: 'assistant', response }]);
    } catch (err) {
      setToast(err.message);
    } finally {
      setAsking(false);
    }
  };

  const handleCitationClick = (citation) => {
    setActiveCitation(citation);
    setViewerState({ type: citation.kind === 'pdf' ? 'pdf' : 'code' });
  };

  return (
    <div className="app">
      <Sidebar
        sources={sources}
        selectedIds={selectedIds}
        onToggleSource={toggleSource}
        onUpload={handleUpload}
        onIngestGithub={handleIngestGithub}
        onDeleteSource={handleDeleteSource}
        busy={busy}
        health={health}
      />
      <ChatPanel
        messages={messages}
        onAsk={handleAsk}
        asking={asking}
        activeCitation={activeCitation}
        onCitationClick={handleCitationClick}
        hasSources={sources.length > 0}
      />
      {viewerState && activeCitation && (
        viewerState.type === 'pdf' ? (
          <PdfViewer
            citation={activeCitation}
            onClose={() => { setViewerState(null); setActiveCitation(null); }}
          />
        ) : (
          <CodeViewer
            citation={activeCitation}
            onClose={() => { setViewerState(null); setActiveCitation(null); }}
          />
        )
      )}
      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
