import { useState } from 'react';
import { ChevronDown, ChevronRight, Quote, AlertTriangle } from 'lucide-react';
import type { QueryResponse } from '../types/api';

interface AnswerPanelProps {
  response: QueryResponse | null;
  querying: boolean;
}

export function AnswerPanel({ response, querying }: AnswerPanelProps) {
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});

  const toggleCitation = (chunkId: string) => {
    setExpandedIds((prev) => ({ ...prev, [chunkId]: !prev[chunkId] }));
  };

  return (
    <section
      aria-labelledby="answer-heading"
      className="rounded-xl border border-slate-800 bg-slate-900/80 p-4"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h2
          id="answer-heading"
          className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300"
        >
          <Quote className="h-4 w-4 text-emerald-400" aria-hidden="true" />
          <span>Answer & Citations</span>
        </h2>

        {response && (
          <span
            className="rounded-full border border-slate-700 bg-slate-800 px-2.5 py-0.5 text-xs text-slate-300"
            data-testid="answer-mode-badge"
          >
            {response.llm_mode_label}
          </span>
        )}
      </div>

      {querying ? (
        <p className="text-sm text-slate-400" role="status">
          Retrieving matching chunks and building grounded response...
        </p>
      ) : !response ? (
        <p
          className="rounded-lg border border-dashed border-slate-700 bg-slate-950/60 p-6 text-center text-xs text-slate-400"
          data-testid="empty-answer"
        >
          Ask a question above to view the grounded answer and expandable source citations.
        </p>
      ) : (
        <div className="space-y-4">
          {!response.has_relevant_context ? (
            <div
              role="status"
              className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/15 p-3 text-sm text-amber-100"
              data-testid="no-context-banner"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <div>
                <p className="font-semibold">No relevant context found</p>
                <p className="text-xs text-amber-200/90">
                  {response.answer} (threshold: {response.similarity_threshold})
                </p>
              </div>
            </div>
          ) : (
            <div
              className="rounded-lg border border-slate-700 bg-slate-950/80 p-4 text-sm leading-relaxed text-slate-100"
              data-testid="answer-text"
            >
              {response.answer}
            </div>
          )}

          {response.citations.length > 0 && (
            <div>
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Source Citations ({response.citations.length})
              </h3>
              <ul className="space-y-2" data-testid="citations-list">
                {response.citations.map((cit, idx) => {
                  const isOpen = Boolean(expandedIds[cit.chunk_id]);
                  const panelId = `citation-panel-${idx}`;
                  return (
                    <li
                      key={cit.chunk_id}
                      className="rounded-lg border border-slate-800 bg-slate-950/60"
                    >
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        aria-controls={panelId}
                        onClick={() => toggleCitation(cit.chunk_id)}
                        className="flex min-h-11 w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs font-medium text-slate-200 hover:bg-slate-900"
                      >
                        <span className="flex items-center gap-2 truncate">
                          {isOpen ? (
                            <ChevronDown className="h-4 w-4 shrink-0 text-sky-400" aria-hidden="true" />
                          ) : (
                            <ChevronRight className="h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
                          )}
                          <span className="truncate font-semibold text-white">
                            {cit.filename}
                          </span>
                          <span className="text-slate-400">
                            (p.{cit.page}, chunk #{cit.chunk_index})
                          </span>
                        </span>
                        <span className="shrink-0 rounded bg-sky-500/15 px-2 py-0.5 font-mono text-xs text-sky-300">
                          score {cit.score.toFixed(3)}
                        </span>
                      </button>

                      {isOpen && (
                        <div
                          id={panelId}
                          className="border-t border-slate-800 px-3 py-2.5 text-xs leading-relaxed text-slate-300"
                        >
                          {cit.text}
                        </div>
                      )}
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
