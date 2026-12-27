// Typed fetch wrappers for all /api/* endpoints.
const BASE = '';

async function handle(response) {
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (body.detail) detail = body.detail;
    } catch { /* keep default */ }
    throw new Error(detail);
  }
  return response.json();
}

export const api = {
  health: () => fetch(`${BASE}/api/health`).then(handle),
  listSources: () => fetch(`${BASE}/api/sources`).then(handle),

  ingestFile: (file) => {
    const form = new FormData();
    form.append('file', file);
    return fetch(`${BASE}/api/ingest/file`, { method: 'POST', body: form }).then(handle);
  },

  ingestGithub: (repoUrl, branch) =>
    fetch(`${BASE}/api/ingest/github`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ repo_url: repoUrl, branch: branch || null }),
    }).then(handle),

  deleteSource: (sourceId) =>
    fetch(`${BASE}/api/sources/${sourceId}`, { method: 'DELETE' }).then(handle),

  pdfUrl: (sourceId) => `${BASE}/api/sources/${sourceId}/pdf`,

  pdfPageImageUrl: (sourceId, page, highlight) =>
    `${BASE}/api/sources/${sourceId}/pdf/page/${page}.png` +
    (highlight ? `?highlight=${encodeURIComponent(highlight)}` : ''),

  listFiles: (sourceId) => fetch(`${BASE}/api/sources/${sourceId}/files`).then(handle),

  getFile: (sourceId, path) =>
    fetch(`${BASE}/api/sources/${sourceId}/file?path=${encodeURIComponent(path)}`).then(handle),

  chat: (question, selectedSourceIds, history = [], topK = 6) =>
    fetch(`${BASE}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        selected_source_ids: selectedSourceIds,
        history,
        top_k: topK,
      }),
    }).then(handle),
};
