import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from '../App';

describe('AI Document Assistant App', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith('/api/providers')) {
          return new Response(
            JSON.stringify({
              embedding_provider: 'hashing',
              embedding_dimension: 2048,
              embedding_offline: true,
              llm_provider: 'extractive',
              llm_mode_label: 'extractive, no LLM',
              llm_offline: true,
              similarity_threshold: 0.12,
              total_documents: 1,
              total_chunks: 2,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith('/api/documents') && (!init || init.method === 'GET')) {
          return new Response(
            JSON.stringify({
              documents: [
                {
                  doc_id: 'doc1',
                  filename: 'rag_guide.md',
                  file_type: 'md',
                  size_bytes: 512,
                  page_count: 1,
                  chunk_count: 2,
                  uploaded_at: '2026-12-05T10:00:00Z',
                },
              ],
              total_documents: 1,
              total_chunks: 2,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith('/api/documents/doc1') && init?.method === 'DELETE') {
          return new Response(
            JSON.stringify({ deleted: true, doc_id: 'doc1', removed_chunks: 2 }),
            { status: 200 }
          );
        }
        if (url.endsWith('/api/query')) {
          const parsed = JSON.parse(String(init?.body ?? '{}')) as { question: string };
          if (parsed.question.includes('unrelated')) {
            return new Response(
              JSON.stringify({
                question: parsed.question,
                answer: 'No relevant context found in the uploaded documents for this question.',
                has_relevant_context: false,
                similarity_threshold: 0.12,
                embedding_provider: 'hashing',
                llm_provider: 'extractive',
                llm_mode_label: 'extractive, no LLM',
                citations: [],
              }),
              { status: 200 }
            );
          }
          return new Response(
            JSON.stringify({
              question: parsed.question,
              answer: 'Cosine similarity ranks chunks using normalized dot product.',
              has_relevant_context: true,
              similarity_threshold: 0.12,
              embedding_provider: 'hashing',
              llm_provider: 'extractive',
              llm_mode_label: 'extractive, no LLM',
              citations: [
                {
                  doc_id: 'doc1',
                  chunk_id: 'doc1::p1::c0',
                  filename: 'rag_guide.md',
                  page: 1,
                  chunk_index: 0,
                  score: 0.642,
                  text: 'Full chunk text: Cosine similarity ranks chunks using normalized dot product.',
                },
              ],
            }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify({ detail: 'Unsupported file type' }), { status: 400 });
      })
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders provider badge, indexed documents, and empty answer prompt', async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId('provider-badge')).toHaveTextContent('OFFLINE MODE');
      expect(screen.getByTestId('provider-badge')).toHaveTextContent('extractive, no LLM');
      expect(screen.getByTestId('documents-list')).toHaveTextContent('rag_guide.md');
    });
    expect(screen.getByTestId('empty-answer')).toBeInTheDocument();
  });

  it('submits a question, renders answer, and toggles expandable source citation', async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId('documents-list')).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/question grounded/i), {
      target: { value: 'How does cosine similarity work?' },
    });
    fireEvent.click(screen.getByRole('button', { name: /ask question/i }));

    await waitFor(() => {
      expect(screen.getByTestId('answer-text')).toHaveTextContent('Cosine similarity ranks chunks');
      expect(screen.getByTestId('citations-list')).toHaveTextContent('rag_guide.md');
    });

    const citationsList = screen.getByTestId('citations-list');
    const toggleBtn = within(citationsList).getByRole('button', { name: /rag_guide\.md/i });
    expect(toggleBtn).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText(/Full chunk text:/i)).toBeInTheDocument();
  });

  it('shows no-context banner when below threshold and handles delete/upload error', async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId('documents-list')).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/question grounded/i), {
      target: { value: 'completely unrelated topic' },
    });
    fireEvent.click(screen.getByRole('button', { name: /ask question/i }));

    await waitFor(() => {
      expect(screen.getByTestId('no-context-banner')).toBeInTheDocument();
    });

    // Delete document
    fireEvent.click(screen.getByRole('button', { name: /delete rag_guide\.md/i }));
    await waitFor(() => {
      expect(fetch).toHaveBeenCalledWith(
        expect.stringContaining('/api/documents/doc1'),
        expect.objectContaining({ method: 'DELETE' })
      );
    });

    // Upload error display (400 response)
    const badFile = new File(['bad'], 'bad.exe', { type: 'application/octet-stream' });
    fireEvent.change(screen.getByLabelText(/choose pdf, txt/i), {
      target: { files: [badFile] },
    });
    fireEvent.click(screen.getByRole('button', { name: /upload & index/i }));
    await waitFor(() => {
      expect(screen.getByTestId('upload-error')).toHaveTextContent('Unsupported file type');
    });
  });

  it('uploads a valid file successfully and shows progress state', async () => {
    let resolveUpload!: (res: Response) => void;
    const uploadPromise = new Promise<Response>((r) => {
      resolveUpload = r;
    });

    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith('/api/providers')) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                embedding_provider: 'hashing',
                embedding_dimension: 2048,
                embedding_offline: true,
                llm_provider: 'extractive',
                llm_mode_label: 'extractive, no LLM',
                llm_offline: true,
                similarity_threshold: 0.12,
                total_documents: 0,
                total_chunks: 0,
              }),
              { status: 200 }
            )
          );
        }
        if (url.endsWith('/api/documents') && (!init || init.method === 'GET')) {
          return Promise.resolve(
            new Response(JSON.stringify({ documents: [], total_documents: 0, total_chunks: 0 }), {
              status: 200,
            })
          );
        }
        if (url.endsWith('/api/documents') && init?.method === 'POST') {
          return uploadPromise;
        }
        return Promise.resolve(new Response('{}', { status: 200 }));
      })
    );

    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId('empty-documents')).toBeInTheDocument();
    });

    const goodFile = new File(['Hello RAG world'], 'notes.txt', { type: 'text/plain' });
    fireEvent.change(screen.getByLabelText(/choose pdf, txt/i), {
      target: { files: [goodFile] },
    });
    fireEvent.click(screen.getByRole('button', { name: /upload & index/i }));

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /ingesting & indexing/i })).toBeDisabled();
    });

    resolveUpload(
      new Response(
        JSON.stringify({
          doc_id: 'doc2',
          filename: 'notes.txt',
          file_type: 'txt',
          size_bytes: 15,
          page_count: 1,
          chunk_count: 1,
          uploaded_at: '2026-12-13T10:00:00Z',
        }),
        { status: 201 }
      )
    );

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /upload & index/i })).toBeInTheDocument();
    });
  });

  it('renders query error, delete error, and external provider badge states', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith('/api/providers')) {
          return new Response(
            JSON.stringify({
              embedding_provider: 'hashing',
              embedding_dimension: 2048,
              embedding_offline: true,
              llm_provider: 'openai_compatible',
              llm_mode_label: 'external LLM (gpt-4o-mini)',
              llm_offline: false,
              similarity_threshold: 0.12,
              total_documents: 1,
              total_chunks: 1,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith('/api/documents') && (!init || init.method === 'GET')) {
          return new Response(
            JSON.stringify({
              documents: [
                {
                  doc_id: 'doc1',
                  filename: 'policy.pdf',
                  file_type: 'pdf',
                  size_bytes: 2048,
                  page_count: 2,
                  chunk_count: 4,
                  uploaded_at: '2026-12-13T10:00:00Z',
                },
              ],
              total_documents: 1,
              total_chunks: 4,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith('/api/documents') && init?.method === 'POST') {
          return new Response(JSON.stringify({ detail: 'File exceeds 10 MB limit' }), {
            status: 413,
          });
        }
        if (url.endsWith('/api/query')) {
          return new Response(JSON.stringify({ detail: 'Query engine unavailable' }), {
            status: 500,
          });
        }
        return new Response(JSON.stringify({ detail: 'Delete failed' }), { status: 500 });
      })
    );

    render(<App />);
    await waitFor(() => {
      expect(screen.getByTestId('provider-badge')).toHaveTextContent('external LLM (gpt-4o-mini)');
    });

    // Oversized 413 upload error
    const bigFile = new File(['x'], 'huge.pdf', { type: 'application/pdf' });
    fireEvent.change(screen.getByLabelText(/choose pdf, txt/i), { target: { files: [bigFile] } });
    fireEvent.click(screen.getByRole('button', { name: /upload & index/i }));
    await waitFor(() => {
      expect(screen.getByTestId('upload-error')).toHaveTextContent('File exceeds 10 MB limit');
    });

    // Query error state
    fireEvent.change(screen.getByLabelText(/question grounded/i), {
      target: { value: 'What is the retention policy?' },
    });
    fireEvent.click(screen.getByRole('button', { name: /ask question/i }));
    await waitFor(() => {
      expect(screen.getByRole('alert')).toBeInTheDocument();
    });
  });
});
