'use client';

import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { ChevronDown, ChevronRight, ExternalLink, FileText } from 'lucide-react';
import { SourceCitation } from '../types';

interface MarkdownMessageProps {
  content: string;
  sources?: SourceCitation[];
  trace?: Record<string, unknown>;
  isStreaming?: boolean;
}

function isSafeUrl(url?: string | null): boolean {
  if (!url) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

const MarkdownMessage = React.memo(function MarkdownMessage({ content, sources, trace, isStreaming }: MarkdownMessageProps) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [activeCitationId, setActiveCitationId] = useState<number | null>(null);

  const validIds = new Set((sources || []).map((s) => s.citation_id));

  const renderCitations = (node: React.ReactNode): React.ReactNode => {
    if (typeof node === 'string') {
      const normalized = node.replace(/【(\d+)】/g, '[$1]');
      const parts = normalized.split(/(\[\d+\])/g);
      return parts.map((part, i) => {
        const m = part.match(/^\[(\d+)\]$/);
        if (m) {
          const cid = Number(m[1]);
          if (validIds.has(cid)) {
            return (
              <button
                key={i}
                type="button"
                onClick={() => {
                  setSourcesOpen(true);
                  setActiveCitationId(cid);
                }}
                aria-label={`View source ${cid}`}
                className="inline-flex items-center justify-center px-1.5 py-0.5 mx-0.5 text-[11px] font-semibold rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 hover:bg-cyan-500/25 transition-colors align-baseline cursor-pointer"
              >
                [{cid}]
              </button>
            );
          }
        }
        return part;
      });
    }
    if (Array.isArray(node)) {
      return node.map((child, idx) => <React.Fragment key={idx}>{renderCitations(child)}</React.Fragment>);
    }
    return node;
  };

  return (
    <div className="space-y-3 text-[15px] leading-relaxed break-words">
      {isStreaming && !content ? (
        <span className="text-xs text-neutral-400 italic">Searching documents...</span>
      ) : (
        <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          h1: ({ children }) => <h1 className="text-xl font-bold mt-4 mb-2">{children}</h1>,
          h2: ({ children }) => <h2 className="text-lg font-semibold mt-3.5 mb-1.5">{children}</h2>,
          h3: ({ children }) => <h3 className="text-base font-semibold mt-3 mb-1">{children}</h3>,
          p: ({ children }) => <p className="mb-2.5 last:mb-0 leading-7">{renderCitations(children)}</p>,
          ul: ({ children }) => <ul className="list-disc pl-6 mb-2.5 space-y-1">{children}</ul>,
          ol: ({ children }) => <ol className="list-decimal pl-6 mb-2.5 space-y-1">{children}</ol>,
          li: ({ children }) => <li className="leading-6">{renderCitations(children)}</li>,
          blockquote: ({ children }) => (
            <blockquote className="border-l-2 border-indigo-500/60 pl-3 italic opacity-90 my-2.5">
              {children}
            </blockquote>
          ),
          code: ({ className, children }) => {
            const isBlock = Boolean(className);
            return isBlock ? (
              <pre className="bg-neutral-900 text-neutral-100 rounded-lg p-3 overflow-x-auto text-xs my-2.5 border border-neutral-800">
                <code>{children}</code>
              </pre>
            ) : (
              <code className="bg-neutral-800/70 text-cyan-300 px-1.5 py-0.5 rounded text-[13px] font-mono">
                {children}
              </code>
            );
          },
          table: ({ children }) => (
            <div className="overflow-x-auto my-3 rounded-lg border border-neutral-700/60">
              <table className="w-full text-sm text-left border-collapse">{children}</table>
            </div>
          ),
          thead: ({ children }) => <thead className="bg-neutral-800/70 text-xs uppercase">{children}</thead>,
          th: ({ children }) => <th className="px-3 py-2 font-semibold border-b border-neutral-700/60">{children}</th>,
          td: ({ children }) => <td className="px-3 py-2 border-b border-neutral-800/60 align-top">{renderCitations(children)}</td>,
          a: ({ href, children }) =>
            isSafeUrl(href) ? (
              <a
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                className="text-cyan-400 hover:underline inline-flex items-center gap-1"
              >
                {children}
              </a>
            ) : (
              <span>{children}</span>
            ),
        }}
      >
        {content}
      </ReactMarkdown>
      )}
      {isStreaming && content && (
        <span className="inline-block w-1.5 h-4 bg-neutral-400 animate-pulse ml-0.5 align-middle" aria-hidden="true" />
      )}

      {sources && sources.length > 0 && (
        <div className="pt-2 border-t border-neutral-800/60">
          <button
            type="button"
            onClick={() => setSourcesOpen((prev) => !prev)}
            aria-expanded={sourcesOpen}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-neutral-400 hover:text-neutral-200 transition-colors"
          >
            {sourcesOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
            <span>Sources ({sources.length})</span>
          </button>

          {sourcesOpen && (() => {
            const groups = new Map<string, { fileName: string; sourceUrl?: string | null; items: SourceCitation[] }>();
            for (const src of sources) {
              const key = src.file_id || src.file_name || String(src.citation_id);
              const existing = groups.get(key);
              if (existing) {
                existing.items.push(src);
              } else {
                groups.set(key, { fileName: src.file_name, sourceUrl: src.source_url, items: [src] });
              }
            }
            return (
              <div className="mt-2 space-y-2.5">
                {Array.from(groups.entries()).map(([groupKey, group]) => (
                  <div key={groupKey} className="rounded-lg border border-neutral-800 bg-neutral-900/50 p-2.5 space-y-2">
                    <div className="flex items-center justify-between gap-2 border-b border-neutral-800/80 pb-1.5 text-xs">
                      <span className="font-medium text-neutral-200 inline-flex items-center gap-1.5">
                        <FileText className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                        {group.fileName}
                        <span className="text-neutral-500 font-normal">
                          ({group.items.length} {group.items.length === 1 ? 'passage' : 'passages'})
                        </span>
                      </span>
                      {isSafeUrl(group.sourceUrl) && (
                        <a
                          href={group.sourceUrl!}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-cyan-400 hover:underline inline-flex items-center gap-1 shrink-0"
                        >
                          Open <ExternalLink className="w-3 h-3" />
                        </a>
                      )}
                    </div>
                    <div className="space-y-1.5">
                      {group.items.map((src) => (
                        <div
                          key={`${src.citation_id}-${src.chunk_id}`}
                          className={`rounded border p-2 text-xs space-y-0.5 transition-colors ${
                            activeCitationId === src.citation_id
                              ? 'border-cyan-500/60 bg-cyan-950/20'
                              : 'border-neutral-800/70 bg-neutral-950/40'
                          }`}
                        >
                          <div className="font-medium text-neutral-300">
                            [{src.citation_id}]{src.section_title ? ` ${src.section_title}` : ''}
                          </div>
                          <p className="text-neutral-400 line-clamp-3">{src.evidence_text}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            );
          })()}
        </div>
      )}
      {trace && Object.keys(trace).length > 0 && (
        <div className="pt-1">
          <button
            type="button"
            onClick={() => setDetailsOpen((prev) => !prev)}
            aria-expanded={detailsOpen}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-neutral-500 hover:text-neutral-300 transition-colors"
          >
            {detailsOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
            <span>Retrieval Details</span>
          </button>
          {detailsOpen && (
            <div className="mt-2 rounded-lg border border-neutral-800 bg-neutral-900/50 p-2.5 text-[11px] text-neutral-400 grid grid-cols-1 sm:grid-cols-2 gap-1.5">
              {Boolean(trace.intent) && <div><span className="text-neutral-500">Intent:</span> {String(trace.intent)}</div>}
              {Boolean(trace.retrieval_mode) && <div><span className="text-neutral-500">Strategy:</span> {String(trace.retrieval_mode)}</div>}
              {Boolean(trace.rewritten_query) && <div className="sm:col-span-2"><span className="text-neutral-500">Rewritten:</span> {String(trace.rewritten_query)}</div>}
              {trace.total_ms !== undefined && <div><span className="text-neutral-500">Retrieval Latency:</span> {String(trace.total_ms)} ms</div>}
              {trace.retries !== undefined && <div><span className="text-neutral-500">Corrective Retries:</span> {String(trace.retries)}</div>}
            </div>
          )}
        </div>
      )}
    </div>
  );
});

export default MarkdownMessage;
