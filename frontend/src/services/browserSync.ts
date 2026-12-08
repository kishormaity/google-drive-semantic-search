import { browserApiService } from './api';
import { browserInference, getBrowserModelFingerprint } from './browserInference';

export interface SyncProgress {
  stage: 'starting' | 'loading_model' | 'embedding' | 'committing' | 'done';
  accepted: number;
  total: number;
}

let activeSyncInFlight = false;

export async function runBrowserSync(
  email: string,
  onProgress?: (p: SyncProgress) => void,
  signal?: AbortSignal
): Promise<{ status: string; total_chunks: number }> {
  if (activeSyncInFlight) {
    throw new Error('Synchronization is already in progress.');
  }
  activeSyncInFlight = true;
  let txId: string | null = null;

  try {
    onProgress?.({ stage: 'starting', accepted: 0, total: 0 });
    const start = await browserApiService.ingestStart(email, signal);
    txId = start.transaction_id;

    const localFp = getBrowserModelFingerprint();
    if (start.expected_fingerprint !== localFp) {
      throw new Error(`Model fingerprint mismatch: expected ${start.expected_fingerprint}, got ${localFp}`);
    }

    if (start.total_chunks > 0) {
      onProgress?.({ stage: 'loading_model', accepted: 0, total: start.total_chunks });
      await browserInference.initializeEmbedding();

      let offset = 0;
      const limit = Math.min(start.batch_size || 8, 16);
      while (offset < start.total_chunks) {
        if (signal?.aborted) throw new Error('Synchronization cancelled.');
        const batch = await browserApiService.ingestBatch(txId, email, offset, limit, signal);
        if (!batch.items.length) break;

        const vectors = await browserInference.embedDocuments(
          batch.items.map((it) => it.text),
          limit
        );
        const submitRes = await browserApiService.ingestVectors(
          txId,
          email,
          localFp,
          batch.items.map((it, idx) => ({ chunk_id: it.chunk_id, vector: vectors[idx] })),
          signal
        );
        offset += batch.items.length;
        onProgress?.({
          stage: 'embedding',
          accepted: submitRes.accepted_vectors,
          total: start.total_chunks,
        });
      }
    }

    onProgress?.({ stage: 'committing', accepted: start.total_chunks, total: start.total_chunks });
    const committed = await browserApiService.ingestCommit(txId, email, signal);
    onProgress?.({ stage: 'done', accepted: committed.total_chunks, total: committed.total_chunks });
    txId = null;
    return committed;
  } catch (err) {
    if (txId) {
      await browserApiService.ingestCancel(txId, email).catch(() => {});
    }
    throw err;
  } finally {
    activeSyncInFlight = false;
  }
}
