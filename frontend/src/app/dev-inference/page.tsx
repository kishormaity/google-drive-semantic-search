'use client';

import React, { useState } from 'react';
import { notFound } from 'next/navigation';
import { browserInference, getBrowserModelFingerprint } from '../../services/browserInference';

const QUERY = 'What is NeuroRoute?';
const DOCS = [
  'NeuroRoute is an intelligent LLM routing system.',
  'NeuroRoute selects appropriate language models for different tasks.',
  'The weather is sunny today.',
  'A database stores structured information.',
];

function dot(a: number[], b: number[]): number {
  return a.reduce((acc, v, i) => acc + v * b[i], 0);
}

export default function DevInferencePage() {
  if (process.env.NODE_ENV === 'production') {
    notFound();
  }

  const [output, setOutput] = useState<string>('Ready. Click Run Benchmark.');
  const [running, setRunning] = useState(false);

  const runBenchmark = async () => {
    setRunning(true);
    setOutput('Initializing WASM models...');
    try {
      const t0 = performance.now();
      const docVecs = await browserInference.embedDocuments(DOCS);
      const qVec = await browserInference.embedQuery(QUERY);
      const embMs = (performance.now() - t0).toFixed(1);

      const norms = docVecs.map((v) => Math.sqrt(dot(v, v)).toFixed(6));
      const sims = docVecs.map((v) => dot(qVec, v).toFixed(6));

      const t1 = performance.now();
      const reranked = await browserInference.rerank(
        QUERY,
        DOCS.map((text, idx) => ({ chunk_id: `doc_${idx + 1}`, text }))
      );
      const rrMs = (performance.now() - t1).toFixed(1);

      setOutput(
        JSON.stringify(
          {
            fingerprint: getBrowserModelFingerprint(),
            dims: qVec.length,
            norms,
            cosineSimilarities: sims,
            embedMs: embMs,
            reranked,
            rerankMs: rrMs,
          },
          null,
          2
        )
      );
    } catch (err: unknown) {
      setOutput(`Error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-100 p-8 space-y-4">
      <h1 className="text-xl font-bold">Dev-Only Browser Inference Benchmark</h1>
      <button
        type="button"
        disabled={running}
        onClick={runBenchmark}
        className="px-4 py-2 rounded bg-indigo-600 text-white text-sm disabled:opacity-50"
      >
        {running ? 'Running...' : 'Run NeuroRoute Benchmark'}
      </button>
      <pre className="p-4 rounded bg-neutral-900 border border-neutral-800 text-xs overflow-auto">
        {output}
      </pre>
    </div>
  );
}
