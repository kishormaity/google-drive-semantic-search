import { Conversation, ConversationSummary, ModelConfig, SourceCitation } from '../types';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000';

let _sessionToken: string | null = null;

export const apiService = {
  setSessionToken(token: string | null) {
    _sessionToken = token;
    if (typeof window !== 'undefined') {
      if (token) localStorage.setItem('intellidocs_session_token', token);
      else localStorage.removeItem('intellidocs_session_token');
    }
  },

  getAuthHeaders(): Record<string, string> {
    const tok = _sessionToken || (typeof window !== 'undefined' ? localStorage.getItem('intellidocs_session_token') : null);
    return tok ? { Authorization: `Bearer ${tok}` } : {};
  },

  async login(email: string, txId?: string): Promise<{ success: boolean; email: string; isNew?: boolean; requires_browser_sync?: boolean; name?: string; picture?: string; requires_auth?: boolean; auth_url?: string; tx_id?: string; status?: string; session_token?: string }> {
    const res = await fetch(`${API_BASE_URL}/api/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...this.getAuthHeaders() },
      body: JSON.stringify(txId ? { email, tx_id: txId } : { email }),
    });
    if (!res.ok) {
      const errorData = await res.json();
      throw new Error(errorData.detail || 'Login failed');
    }
    return res.json();
  },

  async getAuthStatus(userId: string, txId: string): Promise<{ status: string; email: string; error?: string }> {
    const res = await fetch(`${API_BASE_URL}/api/auth/status?user_id=${encodeURIComponent(userId)}&tx_id=${encodeURIComponent(txId)}`);
    if (!res.ok) {
      const errorData = await res.json();
      throw new Error(errorData.detail || 'Failed to check auth status');
    }
    return res.json();
  },

  async listConversations(email: string): Promise<ConversationSummary[]> {
    const res = await fetch(`${API_BASE_URL}/api/conversations?email=${encodeURIComponent(email)}`, {
      headers: { ...this.getAuthHeaders() },
    });
    if (!res.ok) throw new Error('Failed to load conversations');
    return res.json();
  },

  async getConversation(email: string, convId: string): Promise<Conversation> {
    const res = await fetch(
      `${API_BASE_URL}/api/conversation/${convId}?email=${encodeURIComponent(email)}`,
      {
        headers: { ...this.getAuthHeaders() },
      }
    );
    if (!res.ok) throw new Error('Failed to load conversation details');
    return res.json();
  },

  async renameConversation(email: string, convId: string, title: string): Promise<Conversation> {
    const res = await fetch(
      `${API_BASE_URL}/api/conversation/${convId}?email=${encodeURIComponent(email)}`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json', ...this.getAuthHeaders() },
        body: JSON.stringify({ title }),
      }
    );
    if (!res.ok) throw new Error('Failed to rename conversation');
    return res.json();
  },

  async deleteConversation(email: string, convId: string): Promise<void> {
    const res = await fetch(
      `${API_BASE_URL}/api/conversation/${convId}?email=${encodeURIComponent(email)}`,
      {
        method: 'DELETE',
        headers: { ...this.getAuthHeaders() },
      }
    );
    if (!res.ok) throw new Error('Failed to delete conversation');
  },

  /**
   * Connects to the SSE chat stream endpoint.
   * Reads from the stream chunk by chunk and invokes onChunk.
   */
  async streamChat(
    email: string,
    query: string,
    conversationId: string,
    config: ModelConfig,
    onChunk: (text: string) => void,
    onError: (error: string) => void,
    onSources?: (sources: SourceCitation[], trace?: Record<string, unknown>) => void,
    onValidation?: (validation: Record<string, unknown>) => void,
    signal?: AbortSignal
  ): Promise<void> {
    try {
      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...this.getAuthHeaders() },
        signal,
        body: JSON.stringify({
          email,
          query,
          conversation_id: conversationId,
          config_overrides: config,
        }),
      });

      if (!response.ok) {
        let detail = '';
        try {
          const errJson = await response.json();
          detail = errJson?.detail || '';
        } catch {}
        if (response.status === 401) {
          this.setSessionToken(null);
          throw new Error(detail || 'Session expired or unauthorized. Please sign in again.');
        }
        if (response.status === 403) {
          throw new Error(detail || 'Access denied for this workspace.');
        }
        if (response.status === 429) {
          throw new Error(detail || 'Rate limit exceeded. Please wait and try again.');
        }
        throw new Error(detail || `Chat request failed (HTTP ${response.status}).`);
      }

      const reader = response.body?.getReader();
      if (!reader) {
        throw new Error('Response stream reader not available.');
      }

      const decoder = new TextDecoder();
      let buffer = '';

      let accumulatedText = '';
    while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        
        // Retain the last unfinished line in the buffer
        buffer = lines.pop() || '';

        for (const line of lines) {
          const cleanLine = line.trim();
          if (!cleanLine.startsWith('data: ')) continue;
          
          const rawData = cleanLine.substring(6);
          if (rawData === '[DONE]') {
            break;
          }

          try {
            const parsed = JSON.parse(rawData);
            if (parsed.error) {
              onError(parsed.error);
            } else if (parsed.sources && onSources) {
              onSources(parsed.sources, parsed.trace);
            } else if (parsed.validation && onValidation) {
              onValidation(parsed.validation);
            } else if (parsed.text) {
              onChunk(parsed.text);
            }
          } catch (e) {
            console.error('Failed to parse SSE line data', e);
          }
        }
      }
    } catch (err: any) {
      onError(err.message || 'Network streaming error');
    }
  },
};


export interface IngestStartResponse {
  transaction_id: string;
  total_documents: number;
  total_chunks: number;
  batch_size: number;
  expected_fingerprint: string;
  status: string;
  expires_at: number;
}

export interface IngestBatchResponse {
  transaction_id: string;
  offset: number;
  limit: number;
  total_chunks: number;
  items: Array<{ chunk_id: string; text: string }>;
}

export interface ChatPrepareResponse {
  transaction_id: string;
  route: string;
  rewritten_query: string;
  needs_dense: boolean;
  needs_rerank: boolean;
  expected_embedding_fingerprint: string;
  expected_reranker_fingerprint: string;
  status: string;
  expires_at: number;
}

export interface ChatRetrieveResponse {
  transaction_id: string;
  status: string;
  needs_rerank: boolean;
  rewritten_query: string;
  expected_reranker_fingerprint: string;
  candidates: Array<{ chunk_id: string; text: string }>;
}

async function parseErrorDetail(res: Response, fallback: string): Promise<string> {
  try {
    const data = await res.json();
    if (data?.detail) return String(data.detail);
  } catch {}
  return `${fallback} (HTTP ${res.status})`;
}

export const browserApiService = {
  async ingestStart(email: string, signal?: AbortSignal): Promise<IngestStartResponse> {
    const res = await fetch(`${API_BASE_URL}/api/ingest/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...apiService.getAuthHeaders() },
      signal,
      body: JSON.stringify({ email }),
    });
    if (!res.ok) throw new Error(await parseErrorDetail(res, 'Failed to start ingestion'));
    return res.json();
  },

  async ingestBatch(txId: string, email: string, offset: number, limit: number, signal?: AbortSignal): Promise<IngestBatchResponse> {
    const res = await fetch(
      `${API_BASE_URL}/api/ingest/${encodeURIComponent(txId)}/batch?email=${encodeURIComponent(email)}&offset=${offset}&limit=${limit}`,
      { headers: { ...apiService.getAuthHeaders() }, signal }
    );
    if (!res.ok) throw new Error(await parseErrorDetail(res, 'Failed to fetch ingestion batch'));
    return res.json();
  },

  async ingestVectors(
    txId: string,
    email: string,
    fingerprint: string,
    items: Array<{ chunk_id: string; vector: number[] }>,
    signal?: AbortSignal
  ): Promise<{ accepted_vectors: number; remaining_chunks: number; status: string }> {
    const res = await fetch(`${API_BASE_URL}/api/ingest/${encodeURIComponent(txId)}/vectors`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...apiService.getAuthHeaders() },
      signal,
      body: JSON.stringify({ email, fingerprint, items }),
    });
    if (!res.ok) throw new Error(await parseErrorDetail(res, 'Failed to submit vectors'));
    return res.json();
  },

  async ingestCommit(txId: string, email: string, signal?: AbortSignal): Promise<{ status: string; total_chunks: number }> {
    const res = await fetch(`${API_BASE_URL}/api/ingest/${encodeURIComponent(txId)}/commit`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...apiService.getAuthHeaders() },
      signal,
      body: JSON.stringify({ email }),
    });
    if (!res.ok) throw new Error(await parseErrorDetail(res, 'Failed to commit ingestion'));
    return res.json();
  },

  async ingestCancel(txId: string, email: string): Promise<void> {
    await fetch(
      `${API_BASE_URL}/api/ingest/${encodeURIComponent(txId)}?email=${encodeURIComponent(email)}`,
      { method: 'DELETE', headers: { ...apiService.getAuthHeaders() } }
    );
  },

  async chatPrepare(email: string, query: string, conversationId: string, signal?: AbortSignal): Promise<ChatPrepareResponse> {
    const res = await fetch(`${API_BASE_URL}/api/chat/prepare`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...apiService.getAuthHeaders() },
      signal,
      body: JSON.stringify({ email, query, conversation_id: conversationId }),
    });
    if (!res.ok) throw new Error(await parseErrorDetail(res, 'Failed to prepare chat'));
    return res.json();
  },

  async chatRetrieve(
    email: string,
    transactionId: string,
    queryVector?: number[],
    embeddingFingerprint?: string,
    signal?: AbortSignal
  ): Promise<ChatRetrieveResponse> {
    const res = await fetch(`${API_BASE_URL}/api/chat/retrieve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...apiService.getAuthHeaders() },
      signal,
      body: JSON.stringify({
        email,
        transaction_id: transactionId,
        query_vector: queryVector,
        embedding_fingerprint: embeddingFingerprint,
      }),
    });
    if (!res.ok) throw new Error(await parseErrorDetail(res, 'Failed to retrieve candidates'));
    return res.json();
  },

  async chatGenerateStream(
    email: string,
    transactionId: string,
    rerankerFingerprint: string | undefined,
    scores: Array<{ chunk_id: string; score: number }> | undefined,
    onChunk: (text: string) => void,
    onError: (error: string) => void,
    onSources?: (sources: SourceCitation[], trace?: Record<string, unknown>) => void,
    signal?: AbortSignal
  ): Promise<void> {
    const response = await fetch(`${API_BASE_URL}/api/chat/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...apiService.getAuthHeaders() },
      signal,
      body: JSON.stringify({
        email,
        transaction_id: transactionId,
        reranker_fingerprint: rerankerFingerprint,
        scores,
      }),
    });
    if (!response.ok) {
      throw new Error(await parseErrorDetail(response, 'Generation request failed'));
    }
    const reader = response.body?.getReader();
    if (!reader) throw new Error('Response stream reader not available.');
    const decoder = new TextDecoder();
    let buffer = '';
    let accumulatedText = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data: ')) continue;
        const payloadStr = trimmed.slice(6);
        if (payloadStr === '[DONE]') return;
        try {
          const data = JSON.parse(payloadStr);
          if (data.sources && onSources) onSources(data.sources, data.trace);
          if (data.delta) {
            accumulatedText += data.delta;
            onChunk(accumulatedText);
          } else if (data.text) {
            accumulatedText = data.text;
            onChunk(accumulatedText);
          }
          if (data.error) onError(data.error);
        } catch {}
      }
    }
  },
};
