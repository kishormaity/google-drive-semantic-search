import { SourceCitation } from '../types';
import { browserApiService } from './api';
import {
  browserInference,
  getBrowserModelFingerprint,
  getBrowserRerankerFingerprint,
} from './browserInference';

export async function runBrowserChat(
  email: string,
  query: string,
  conversationId: string,
  onChunk: (text: string) => void,
  onError: (error: string) => void,
  onSources?: (sources: SourceCitation[], trace?: Record<string, unknown>) => void,
  signal?: AbortSignal
): Promise<void> {
  const prep = await browserApiService.chatPrepare(email, query, conversationId, signal);

  let queryVector: number[] | undefined;
  let embFp: string | undefined;
  if (prep.needs_dense) {
    embFp = getBrowserModelFingerprint();
    if (prep.expected_embedding_fingerprint !== embFp) {
      throw new Error('Embedding model fingerprint mismatch.');
    }
    queryVector = await browserInference.embedQuery(prep.rewritten_query);
  }

  const ret = await browserApiService.chatRetrieve(
    email,
    prep.transaction_id,
    queryVector,
    embFp,
    signal
  );

  let rerankFp: string | undefined;
  let scores: Array<{ chunk_id: string; score: number }> | undefined;
  if (ret.needs_rerank && ret.candidates.length > 0) {
    rerankFp = getBrowserRerankerFingerprint();
    if (ret.expected_reranker_fingerprint !== rerankFp) {
      throw new Error('Reranker model fingerprint mismatch.');
    }
    scores = await browserInference.rerank(ret.rewritten_query, ret.candidates);
  }

  await browserApiService.chatGenerateStream(
    email,
    prep.transaction_id,
    rerankFp,
    scores,
    onChunk,
    onError,
    onSources,
    signal
  );
}
