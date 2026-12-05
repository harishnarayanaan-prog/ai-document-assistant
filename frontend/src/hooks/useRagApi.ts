import type {
  DeleteDocumentResponse,
  DocumentListResponse,
  DocumentMetadata,
  ProvidersStatusResponse,
  QueryResponse,
} from '../types/api';

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000';

async function parseOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const data = (await response.json()) as { detail?: string };
      if (data.detail) detail = data.detail;
    } catch {
      // Ignore parse error on non-JSON error responses
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const ragApi = {
  getProviders: async () =>
    parseOrThrow<ProvidersStatusResponse>(
      await fetch(`${API_BASE_URL}/api/providers`)
    ),
  listDocuments: async () =>
    parseOrThrow<DocumentListResponse>(
      await fetch(`${API_BASE_URL}/api/documents`)
    ),
  uploadDocument: async (file: File) => {
    const body = new FormData();
    body.append('file', file);
    return parseOrThrow<DocumentMetadata>(
      await fetch(`${API_BASE_URL}/api/documents`, {
        method: 'POST',
        body,
      })
    );
  },
  deleteDocument: async (docId: string) =>
    parseOrThrow<DeleteDocumentResponse>(
      await fetch(`${API_BASE_URL}/api/documents/${encodeURIComponent(docId)}`, {
        method: 'DELETE',
      })
    ),
  query: async (question: string, topK: number) =>
    parseOrThrow<QueryResponse>(
      await fetch(`${API_BASE_URL}/api/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, top_k: topK }),
      })
    ),
};
