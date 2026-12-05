import { useRef, useState, type FormEvent } from 'react';
import { UploadCloud } from 'lucide-react';

interface UploadPanelProps {
  uploading: boolean;
  error: string | null;
  onUpload: (file: File) => Promise<void>;
}

export function UploadPanel({ uploading, error, onUpload }: UploadPanelProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!selectedFile) return;
    await onUpload(selectedFile);
    setSelectedFile(null);
    if (inputRef.current) {
      inputRef.current.value = '';
    }
  };

  return (
    <section
      aria-labelledby="upload-heading"
      className="rounded-xl border border-slate-800 bg-slate-900/80 p-4"
    >
      <h2
        id="upload-heading"
        className="mb-3 flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300"
      >
        <UploadCloud className="h-4 w-4 text-sky-400" aria-hidden="true" />
        <span>Upload Document</span>
      </h2>

      <form onSubmit={(e) => void handleSubmit(e)} className="space-y-3">
        <div>
          <label
            htmlFor="document-file-input"
            className="mb-1.5 block text-xs font-medium text-slate-300"
          >
            Choose PDF, TXT, or Markdown (.md) file (max 10 MB)
          </label>
          <input
            ref={inputRef}
            id="document-file-input"
            name="file"
            type="file"
            accept=".pdf,.txt,.md"
            onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
            className="block w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-xs text-slate-200 file:mr-3 file:rounded-md file:border-0 file:bg-sky-600 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-white hover:file:bg-sky-500"
          />
        </div>

        <button
          type="submit"
          disabled={!selectedFile || uploading}
          className="min-h-11 w-full rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-sky-500 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500"
        >
          {uploading ? 'Ingesting & Indexing...' : 'Upload & Index Document'}
        </button>
      </form>

      {error && (
        <p
          role="alert"
          className="mt-3 rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200"
          data-testid="upload-error"
        >
          {error}
        </p>
      )}
    </section>
  );
}
