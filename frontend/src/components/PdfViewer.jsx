import { BadgeCheck, FileText, Quote, X } from 'lucide-react';
import { api } from '../api/client.js';

// PDF viewer: shows the cited page (rendered by the backend page-image
// helper) with the verified quote highlighted, jumping straight to
// targetPage for the clicked citation.
export default function PdfViewer({ citation, onClose }) {
  const imageUrl = api.pdfPageImageUrl(
    citation.source_id, citation.page_number, citation.quote);
  return (
    <section className="viewer">
      <header className="viewer-head">
        <div className="viewer-title">
          <FileText size={17} />
          <div>
            <div className="viewer-name">{citation.source_name}</div>
            <div className="viewer-sub">Page {citation.page_number} · cited passage highlighted</div>
          </div>
        </div>
        <span className={`badge badge-${citation.status}`}>
          <BadgeCheck size={11} /> {citation.status}
        </span>
        <button className="viewer-close" onClick={onClose} title="Close viewer">
          <X size={17} />
        </button>
      </header>
      <div className="viewer-body pdf-body">
        <img className="pdf-page" src={imageUrl} alt={`Page ${citation.page_number}`} />
      </div>
      <footer className="viewer-quote">
        <Quote size={14} />
        <span>“{citation.quote}”</span>
      </footer>
    </section>
  );
}
