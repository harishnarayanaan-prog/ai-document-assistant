import { useState, type FormEvent } from 'react';
import { Search } from 'lucide-react';

interface QueryPanelProps {
  querying: boolean;
  error: string | null;
  onQuery: (question: string, topK: number) => Promise<void>;
}

export function QueryPanel({ querying, error, onQuery }: QueryPanelProps) {
  const [question, setQuestion] = useState<string>('');
  const [topK, setTopK] = useState<number>(4);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    await onQuery(question.trim(), topK);
  };

  return (
    <section
      aria-labelledby="query-heading"
      className="rounded-xl border border-slate-800 bg-slate-900/80 p-4"
    >
      <h2
        id="query-heading"
        className="mb-3 flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300"
      >
        <Search className="h-4 w-4 text-sky-400" aria-hidden="true" />
        <span>Ask a Question</span>
      </h2>

      <form onSubmit={(e) => void handleSubmit(e)} className="space-y-3">
        <div>
          <label
            htmlFor="question-input"
            className="mb-1.5 block text-xs font-medium text-slate-300"
          >
            Question grounded in your uploaded documents
          </label>
          <textarea
            id="question-input"
            name="question"
            rows={3}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="e.g., How does cosine similarity rank retrieved chunks?"
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <label htmlFor="topk-select" className="text-xs text-slate-300">
              Top-K Chunks
            </label>
            <select
              id="topk-select"
              name="top_k"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="min-h-10 rounded-lg border border-slate-700 bg-slate-950 px-2.5 text-sm text-slate-100"
            >
              {[2, 4, 6, 8].map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </div>

          <button
            type="submit"
            disabled={!question.trim() || querying}
            className="min-h-11 rounded-lg bg-emerald-600 px-5 py-2 text-sm font-semibold text-white transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500"
          >
            {querying ? 'Searching & Answering...' : 'Ask Question'}
          </button>
        </div>
      </form>

      {error && (
        <p
          role="alert"
          className="mt-3 rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200"
          data-testid="query-error"
        >
          {error}
        </p>
      )}
    </section>
  );
}
