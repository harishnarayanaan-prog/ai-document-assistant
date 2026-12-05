export interface DocumentMetadata {
  doc_id: string;
  filename: string;
  file_type: string;
  size_bytes: number;
  page_count: number;
  chunk_count: number;
  uploaded_at: string;
}

export interface DocumentListResponse {
  documents: DocumentMetadata[];
  total_documents: number;
  total_chunks: number;
}

export interface DeleteDocumentResponse {
  deleted: boolean;
  doc_id: string;
  removed_chunks: number;
}

export interface CitedChunk {
  doc_id: string;
  chunk_id: string;
  filename: string;
  page: number;
  chunk_index: number;
  score: number;
  text: string;
}

export interface QueryResponse {
  question: string;
  answer: string;
  has_relevant_context: boolean;
  similarity_threshold: number;
  embedding_provider: string;
  llm_provider: string;
  llm_mode_label: string;
  citations: CitedChunk[];
}

export interface ProvidersStatusResponse {
  embedding_provider: string;
  embedding_dimension: number;
  embedding_offline: boolean;
  llm_provider: string;
  llm_mode_label: string;
  llm_offline: boolean;
  similarity_threshold: number;
  total_documents: number;
  total_chunks: number;
}
