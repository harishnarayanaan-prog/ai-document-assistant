import { useCallback, useEffect, useState } from 'react';
import { AnswerPanel } from './components/AnswerPanel';
import { DocumentList } from './components/DocumentList';
import { HeaderBar } from './components/HeaderBar';
import { QueryPanel } from './components/QueryPanel';
import { UploadPanel } from './components/UploadPanel';
import { ragApi } from './hooks/useRagApi';
import type {
  DocumentMetadata,
  ProvidersStatusResponse,
  QueryResponse,
} from './types/api';

export function App() {
  const [providers, setProviders] = useState<ProvidersStatusResponse | null>(null);
  const [loadingProviders, setLoadingProviders] = useState<boolean>(true);
  const [documents, setDocuments] = useState<DocumentMetadata[]>([]);
  const [totalChunks, setTotalChunks] = useState<number>(0);
  const [loadingDocs, setLoadingDocs] = useState<boolean>(true);

  const [uploading, setUploading] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const [querying, setQuerying] = useState<boolean>(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [queryResponse, setQueryResponse] = useState<QueryResponse | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [provRes, docsRes] = await Promise.all([
        ragApi.getProviders(),
        ragApi.listDocuments(),
      ]);
      setProviders(provRes);
      setDocuments(docsRes.documents);
      setTotalChunks(docsRes.total_chunks);
    } catch {
      // Handled gracefully by status indicators
    } finally {
      setLoadingProviders(false);
      setLoadingDocs(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const handleUpload = async (file: File) => {
    setUploading(true);
    setUploadError(null);
    try {
      await ragApi.uploadDocument(file);
      await refreshAll();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId: string) => {
    setDeletingId(docId);
    setUploadError(null);
    try {
      await ragApi.deleteDocument(docId);
      await refreshAll();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Delete failed');
    } finally {
      setDeletingId(null);
    }
  };

  const handleQuery = async (question: string, topK: number) => {
    setQuerying(true);
    setQueryError(null);
    try {
      const res = await ragApi.query(question, topK);
      setQueryResponse(res);
    } catch (err) {
      setQueryError(err instanceof Error ? err.message : 'Query failed');
    } finally {
      setQuerying(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <HeaderBar providers={providers} loadingProviders={loadingProviders} />

      <main className="mx-auto grid max-w-6xl grid-cols-1 gap-6 px-4 py-6 sm:px-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-5">
          <UploadPanel
            uploading={uploading}
            error={uploadError}
            onUpload={handleUpload}
          />
          <DocumentList
            documents={documents}
            totalChunks={totalChunks}
            loading={loadingDocs}
            deletingId={deletingId}
            onDelete={handleDelete}
          />
        </div>

        <div className="space-y-4 lg:col-span-7">
          <QueryPanel
            querying={querying}
            error={queryError}
            onQuery={handleQuery}
          />
          <AnswerPanel response={queryResponse} querying={querying} />
        </div>
      </main>
    </div>
  );
}

export default App;
