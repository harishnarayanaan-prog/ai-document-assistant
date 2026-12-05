import { BookOpenCheck, Cpu, WifiOff } from 'lucide-react';
import type { ProvidersStatusResponse } from '../types/api';

interface HeaderBarProps {
  providers: ProvidersStatusResponse | null;
  loadingProviders: boolean;
}

export function HeaderBar({ providers, loadingProviders }: HeaderBarProps) {
  const isOffline =
    providers ? providers.embedding_offline && providers.llm_offline : true;

  return (
    <header className="border-b border-slate-800 bg-slate-900/90 px-4 py-4 sm:px-6">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-sky-500/40 bg-sky-500/15 text-sky-300">
            <BookOpenCheck className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-white sm:text-xl">
              AI Document Assistant
            </h1>
            <p className="text-xs text-slate-400">
              Offline-First RAG over PDF, TXT, and Markdown with Source Citations
            </p>
          </div>
        </div>

        <div
          className="flex flex-wrap items-center gap-2"
          role="status"
          aria-live="polite"
          data-testid="provider-badge"
        >
          <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 text-xs font-semibold text-emerald-200">
            <WifiOff className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{isOffline ? 'OFFLINE MODE' : 'EXTERNAL LLM MODE'}</span>
          </span>

          <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-800 px-3 py-1 text-xs text-slate-200">
            <Cpu className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
            {loadingProviders ? (
              <span>Checking providers...</span>
            ) : providers ? (
              <span>
                Embed: <strong>{providers.embedding_provider}</strong> | Answerer:{' '}
                <strong>{providers.llm_mode_label}</strong>
              </span>
            ) : (
              <span>Providers unavailable</span>
            )}
          </span>
        </div>
      </div>
    </header>
  );
}
