export const BROWSER_MODEL_CONFIG = {
  embeddingModel: 'Xenova/all-MiniLM-L6-v2',
  embeddingRevision: '751bff37182d3f1213fa05d7196b954e230abad9',
  rerankerModel: 'Xenova/ms-marco-MiniLM-L-6-v2',
  rerankerRevision: 'a09144355adeed5f58c8ed011d209bf8ee5a1fec',
  quantization: 'q8',
  dimensions: 384,
  pooling: 'mean',
  normalization: 'l2',
  transformersVersion: '3.7.6',
  executionBackend: 'wasm',
} as const;

export function getBrowserModelFingerprint(): string {
  return [
    BROWSER_MODEL_CONFIG.executionBackend,
    BROWSER_MODEL_CONFIG.embeddingModel,
    BROWSER_MODEL_CONFIG.embeddingRevision,
    BROWSER_MODEL_CONFIG.quantization,
    BROWSER_MODEL_CONFIG.dimensions,
    BROWSER_MODEL_CONFIG.pooling,
    BROWSER_MODEL_CONFIG.normalization,
    BROWSER_MODEL_CONFIG.transformersVersion,
  ].join('|');
}

export function getBrowserRerankerFingerprint(): string {
  return [
    BROWSER_MODEL_CONFIG.executionBackend,
    BROWSER_MODEL_CONFIG.rerankerModel,
    BROWSER_MODEL_CONFIG.rerankerRevision,
    BROWSER_MODEL_CONFIG.quantization,
    BROWSER_MODEL_CONFIG.transformersVersion,
  ].join('|');
}

export interface ProgressEventPayload {
  requestId: string;
  model: 'embedding' | 'reranker';
  progress: unknown;
}

export interface RerankCandidate {
  chunk_id: string;
  text: string;
}

export interface RerankScore {
  chunk_id: string;
  score: number;
}

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (reason?: unknown) => void;
  timer: ReturnType<typeof setTimeout>;
}

class BrowserInferenceService {
  private worker: Worker | null = null;
  private pending = new Map<string, PendingRequest>();
  private progressListeners = new Set<(ev: ProgressEventPayload) => void>();
  private embeddingReady = false;
  private rerankerReady = false;
  private initEmbPromise: Promise<void> | null = null;
  private initRerankPromise: Promise<void> | null = null;

  private ensureWorker(): Worker {
    if (typeof window === 'undefined') {
      throw new Error('BrowserInferenceService is only available in the browser.');
    }
    if (!this.worker) {
      this.worker = new Worker(new URL('../workers/inference.worker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onmessage = (event: MessageEvent) => {
        const { type, requestId, result, error, model, progress } = event.data || {};
        if (type === 'progress') {
          this.progressListeners.forEach((cb) => cb({ requestId, model, progress }));
          return;
        }
        const entry = this.pending.get(requestId);
        if (!entry) return;
        clearTimeout(entry.timer);
        this.pending.delete(requestId);
        if (type === 'error') {
          entry.reject(new Error(error || 'Worker inference error'));
        } else {
          entry.resolve(result);
        }
      };
      this.worker.onerror = (err: ErrorEvent) => {
        const msg = err.message || 'Inference worker crashed';
        this.rejectAllPending(new Error(msg));
        this.dispose();
      };
    }
    return this.worker;
  }

  private rejectAllPending(err: Error) {
    this.pending.forEach((entry) => {
      clearTimeout(entry.timer);
      entry.reject(err);
    });
    this.pending.clear();
  }

  private callWorker<T>(action: string, payload: unknown, timeoutMs = 120000): Promise<T> {
    const worker = this.ensureWorker();
    const requestId = `req_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(requestId);
        reject(new Error(`Inference request timed out after ${timeoutMs}ms`));
      }, timeoutMs);
      this.pending.set(requestId, {
        resolve: resolve as (v: unknown) => void,
        reject,
        timer,
      });
      worker.postMessage({ requestId, action, payload });
    });
  }

  async initializeEmbedding(): Promise<void> {
    if (this.embeddingReady) return;
    if (!this.initEmbPromise) {
      this.initEmbPromise = this.callWorker('init_embedding', {})
        .then(() => {
          this.embeddingReady = true;
        })
        .finally(() => {
          this.initEmbPromise = null;
        });
    }
    return this.initEmbPromise;
  }

  async initializeReranker(): Promise<void> {
    if (this.rerankerReady) return;
    if (!this.initRerankPromise) {
      this.initRerankPromise = this.callWorker('init_reranker', {})
        .then(() => {
          this.rerankerReady = true;
        })
        .finally(() => {
          this.initRerankPromise = null;
        });
    }
    return this.initRerankPromise;
  }

  async embedQuery(text: string): Promise<number[]> {
    const res = await this.callWorker<{ vectors: number[][] }>('embed', { texts: [text], batchSize: 1 });
    return res.vectors[0];
  }

  async embedDocuments(documents: string[], batchSize = 8): Promise<number[][]> {
    const res = await this.callWorker<{ vectors: number[][] }>('embed', { texts: documents, batchSize });
    return res.vectors;
  }

  async rerank(query: string, candidates: RerankCandidate[]): Promise<RerankScore[]> {
    const res = await this.callWorker<{ results: RerankScore[] }>('rerank', { query, candidates });
    return res.results;
  }

  getStatus() {
    return {
      embeddingReady: this.embeddingReady,
      rerankerReady: this.rerankerReady,
      pendingCount: this.pending.size,
      config: BROWSER_MODEL_CONFIG,
    };
  }

  subscribeToProgress(callback: (ev: ProgressEventPayload) => void): () => void {
    this.progressListeners.add(callback);
    return () => {
      this.progressListeners.delete(callback);
    };
  }

  cancel(requestId: string): boolean {
    const entry = this.pending.get(requestId);
    if (!entry) return false;
    clearTimeout(entry.timer);
    this.pending.delete(requestId);
    entry.reject(new Error('Inference request cancelled'));
    return true;
  }

  dispose(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.rejectAllPending(new Error('Inference worker disposed'));
    this.embeddingReady = false;
    this.rerankerReady = false;
    this.initEmbPromise = null;
    this.initRerankPromise = null;
  }
}

export const browserInference = new BrowserInferenceService();
