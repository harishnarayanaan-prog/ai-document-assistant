import { FileText, Trash2 } from 'lucide-react';
import type { DocumentMetadata } from '../types/api';

interface DocumentListProps {
  documents: DocumentMetadata[];
  totalChunks: number;
  loading: boolean;
  deletingId: string | null;
  onDelete: (docId: string) => Promise<void>;
}

export function DocumentList({
  documents,
  totalChunks,
  loading,
  deletingId,
  onDelete,
}: DocumentListProps) {
  return (
    <section
      aria-labelledby="documents-heading"
      className="rounded-xl border border-slate-800 bg-slate-900/80 p-4"
    >
      <div className="mb-3 flex items-center justify-between">
        <h2
          id="documents-heading"
          className="text-sm font-semibold uppercase tracking-wider text-slate-300"
        >
          Indexed Documents
        </h2>
        <span className="text-xs text-slate-400">
          {documents.length} docs / {totalChunks} chunks
        </span>
      </div>

      {loading ? (
        <p className="text-xs text-slate-400" role="status">
          Loading indexed documents...
        </p>
      ) : documents.length === 0 ? (
        <p
          className="rounded-lg border border-dashed border-slate-700 bg-slate-950/60 p-4 text-center text-xs text-slate-400"
          data-testid="empty-documents"
        >
          No documents indexed yet. Upload a PDF, TXT, or MD file to start querying.
        </p>
      ) : (
        <ul className="space-y-2" data-testid="documents-list">
          {documents.map((doc) => (
            <li
              key={doc.doc_id}
              className="flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2.5"
            >
              <div className="min-w-0">
                <p className="flex items-center gap-1.5 truncate text-sm font-medium text-slate-100">
                  <FileText className="h-4 w-4 shrink-0 text-sky-400" aria-hidden="true" />
                  <span className="truncate">{doc.filename}</span>
                </p>
                <p className="text-xs text-slate-400">
                  {doc.file_type.toUpperCase()} · {doc.page_count} page(s) ·{' '}
                  {doc.chunk_count} chunk(s) · {(doc.size_bytes / 1024).toFixed(1)} KB
                </p>
              </div>

              <button
                type="button"
                onClick={() => void onDelete(doc.doc_id)}
                disabled={deletingId === doc.doc_id}
                aria-label={`Delete ${doc.filename}`}
                className="inline-flex min-h-9 min-w-9 shrink-0 items-center justify-center rounded-md border border-slate-700 bg-slate-800 px-2.5 text-xs font-medium text-rose-300 transition hover:border-rose-500/50 hover:bg-rose-500/20 disabled:opacity-50"
              >
                <Trash2 className="h-4 w-4" aria-hidden="true" />
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
