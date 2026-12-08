import {
  AutoModelForSequenceClassification,
  AutoTokenizer,
  env,
  pipeline,
} from '@huggingface/transformers';

// Enforce WASM-only execution; never fall back to WebGPU.
env.allowLocalModels = false;
env.useBrowserCache = true;

const EMBEDDING_MODEL = 'Xenova/all-MiniLM-L6-v2';
const EMBEDDING_REVISION = '751bff37182d3f1213fa05d7196b954e230abad9';
const RERANKER_MODEL = 'Xenova/ms-marco-MiniLM-L-6-v2';
const RERANKER_REVISION = 'a09144355adeed5f58c8ed011d209bf8ee5a1fec';
const EMBEDDING_DIMS = 384;
const DEFAULT_BATCH_SIZE = 8;

type FeatureExtractor = Awaited<ReturnType<typeof pipeline<'feature-extraction'>>>;
type SequenceTokenizer = Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
type SequenceModel = Awaited<ReturnType<typeof AutoModelForSequenceClassification.from_pretrained>>;

let embedderPromise: Promise<FeatureExtractor> | null = null;
let rerankerPromise: Promise<{ tokenizer: SequenceTokenizer; model: SequenceModel }> | null = null;

function postProgress(requestId: string, model: 'embedding' | 'reranker', progress: unknown) {
  self.postMessage({
    type: 'progress',
    requestId,
    model,
    progress,
  });
}

async function getEmbedder(requestId: string): Promise<FeatureExtractor> {
  if (!embedderPromise) {
    embedderPromise = pipeline('feature-extraction', EMBEDDING_MODEL, {
      revision: EMBEDDING_REVISION,
      dtype: 'q8',
      device: 'wasm',
      progress_callback: (p: unknown) => postProgress(requestId, 'embedding', p),
    }).catch((err) => {
      embedderPromise = null;
      throw err;
    });
  }
  return embedderPromise;
}

async function getReranker(requestId: string) {
  if (!rerankerPromise) {
    rerankerPromise = Promise.all([
      AutoTokenizer.from_pretrained(RERANKER_MODEL, {
        revision: RERANKER_REVISION,
        progress_callback: (p: unknown) => postProgress(requestId, 'reranker', p),
      }),
      AutoModelForSequenceClassification.from_pretrained(RERANKER_MODEL, {
        revision: RERANKER_REVISION,
        dtype: 'q8',
        device: 'wasm',
        progress_callback: (p: unknown) => postProgress(requestId, 'reranker', p),
      }),
    ])
      .then(([tokenizer, model]) => ({ tokenizer, model }))
      .catch((err) => {
        rerankerPromise = null;
        throw err;
      });
  }
  return rerankerPromise;
}

function validateAndNormalizeVector(raw: ArrayLike<number>): number[] {
  if (raw.length !== EMBEDDING_DIMS) {
    throw new Error(`Expected ${EMBEDDING_DIMS} dimensions, got ${raw.length}`);
  }
  const vec: number[] = new Array(EMBEDDING_DIMS);
  let sumSq = 0;
  for (let i = 0; i < EMBEDDING_DIMS; i++) {
    const v = Number(raw[i]);
    if (!Number.isFinite(v)) {
      throw new Error('Non-finite value in embedding vector');
    }
    vec[i] = v;
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm === 0) {
    throw new Error('Zero-norm embedding vector');
  }
  if (Math.abs(norm - 1.0) > 1e-3) {
    for (let i = 0; i < EMBEDDING_DIMS; i++) {
      vec[i] /= norm;
    }
  }
  return vec;
}

async function handleEmbed(requestId: string, texts: string[], batchSize = DEFAULT_BATCH_SIZE) {
  if (!Array.isArray(texts) || texts.length === 0) {
    throw new Error('texts must be a non-empty array');
  }
  const embedder = await getEmbedder(requestId);
  const vectors: number[][] = [];
  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize).map((t) => {
      const cleaned = (t || '').trim();
      if (!cleaned) throw new Error('Cannot embed empty text');
      return cleaned;
    });
    const output = await embedder(batch, { pooling: 'mean', normalize: true });
    const data = output.data as Float32Array;
    for (let j = 0; j < batch.length; j++) {
      const slice = data.subarray(j * EMBEDDING_DIMS, (j + 1) * EMBEDDING_DIMS);
      vectors.push(validateAndNormalizeVector(slice));
    }
  }
  return vectors;
}

async function handleRerank(
  requestId: string,
  query: string,
  candidates: Array<{ chunk_id: string; text: string }>
) {
  if (!query || !query.trim()) {
    throw new Error('Query cannot be empty');
  }
  if (!Array.isArray(candidates) || candidates.length === 0) {
    return [];
  }
  const { tokenizer, model } = await getReranker(requestId);
  const queries = candidates.map(() => query.trim());
  const docs = candidates.map((c) => (c.text || '').slice(0, 1500));
  const inputs = tokenizer(queries, {
    text_pair: docs,
    padding: true,
    truncation: true,
  });
  const output = await model(inputs);
  const logits = output.logits.data as Float32Array;
  const scored = candidates.map((c, idx) => {
    const score = Number(logits[idx]);
    if (!Number.isFinite(score)) {
      throw new Error('Non-finite cross-encoder score');
    }
    return { chunk_id: c.chunk_id, score };
  });
  scored.sort((a, b) => b.score - a.score);
  return scored;
}

self.onmessage = async (event: MessageEvent) => {
  const { requestId, action, payload } = event.data || {};
  try {
    if (action === 'init_embedding') {
      await getEmbedder(requestId);
      self.postMessage({ type: 'result', requestId, result: { ready: true } });
    } else if (action === 'init_reranker') {
      await getReranker(requestId);
      self.postMessage({ type: 'result', requestId, result: { ready: true } });
    } else if (action === 'embed') {
      const vectors = await handleEmbed(requestId, payload?.texts, payload?.batchSize);
      self.postMessage({ type: 'result', requestId, result: { vectors } });
    } else if (action === 'rerank') {
      const results = await handleRerank(requestId, payload?.query, payload?.candidates);
      self.postMessage({ type: 'result', requestId, result: { results } });
    } else {
      throw new Error(`Unknown worker action: ${String(action)}`);
    }
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({ type: 'error', requestId, error: message });
  }
};
