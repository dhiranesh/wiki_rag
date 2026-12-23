import React, { useEffect, useRef, useState } from 'react';
import {
  SparkleIcon,
  CopyIcon,
  CheckIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  AlertIcon,
  FileTextIcon,
  ExternalLinkIcon,
} from './Icons.jsx';
import MarkdownText from './MarkdownText.jsx';
import { formatTime } from '../utils/storage.js';
import { fetchAuthorizedImageBlobUrl } from '../api/client.js';

/**
 * Fetches original figure crops from answer_images[].url with X-API-Key.
 */
function AuthenticatedImage({ item, settings, onZoom }) {
  const [src, setSrc] = useState(null);
  const [error, setError] = useState(null);

  const label =
    item.caption ||
    item.title ||
    (item.source_file || item.doc || item.doc_id
      ? `${item.source_file || item.doc || item.doc_id}${item.page ? ` · p.${item.page}` : ''}`
      : 'Figure crop');

  useEffect(() => {
    setSrc(null);
    setError(null);
    let active = true;
    let objectUrl = null;
    const controller = new AbortController();

    async function load() {
      if (!item?.url) {
        setError('Missing image URL');
        return;
      }
      if (item.url.startsWith('data:')) {
        setSrc(item.url);
        return;
      }
      try {
        objectUrl = await fetchAuthorizedImageBlobUrl(
          item.url,
          settings,
          controller.signal
        );
        if (active) setSrc(objectUrl);
        else URL.revokeObjectURL(objectUrl);
      } catch (err) {
        if (active && err.name !== 'AbortError') {
          setError(err.message || 'Could not load image');
        }
      }
    }

    load();
    return () => {
      active = false;
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [item?.url, settings.ragBaseUrl, settings.apiKey, settings.useDevProxy]);

  return (
    <div className="figure-card">
      {error ? (
        <div className="figure-error">{error}</div>
      ) : !src ? (
        <div className="figure-loading">Loading crop…</div>
      ) : (
        <button
          type="button"
          className="figure-img-btn"
          onClick={() => onZoom({ src, title: label })}
          title="Click to enlarge"
        >
          <img src={src} alt={label} />
        </button>
      )}
      <div className="figure-caption">{label}</div>
    </div>
  );
}

function Disclosure({ label, count, defaultOpen = false, children }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="disclosure">
      <button
        type="button"
        className="disclosure-trigger"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
      >
        <span>
          {label} {typeof count === 'number' ? `(${count})` : ''}
        </span>
        {open ? <ChevronUpIcon size={14} /> : <ChevronDownIcon size={14} />}
      </button>
      {open && <div className="disclosure-body">{children}</div>}
    </div>
  );
}

function formatCitation(cite) {
  if (typeof cite === 'string') return cite;
  const prefix = cite.citation_id !== undefined ? `[${cite.citation_id}] ` : '';
  const doc =
    cite.source_file || cite.doc || cite.doc_id || cite.document || cite.source || cite.file || 'Source';
  const page =
    cite.page ??
    cite.page_number ??
    (Array.isArray(cite.metadata?.page_numbers) && cite.metadata.page_numbers.length > 0
      ? cite.metadata.page_numbers.join(', ')
      : null);
  return page !== undefined && page !== null && page !== ''
    ? `${prefix}${doc} · p.${page}`
    : `${prefix}${doc}`;
}

function formatChunkMeta(chunk, idx) {
  if (typeof chunk === 'string') return { title: `Chunk ${idx + 1}`, text: chunk };
  const isBackendMerged =
    typeof chunk.source_file === 'string' || typeof chunk.merge_score === 'number';
  const doc = isBackendMerged
    ? chunk.source_file || chunk.doc_id || `Chunk ${idx + 1}`
    : chunk.doc || chunk.source_file || chunk.document || chunk.source || `Chunk ${idx + 1}`;
  const page =
    chunk.page ??
    chunk.page_number ??
    (Array.isArray(chunk.metadata?.page_numbers) && chunk.metadata.page_numbers.length > 0
      ? chunk.metadata.page_numbers.join(', ')
      : null);
  const rawScore =
    typeof chunk.score === 'number'
      ? chunk.score
      : typeof chunk.merge_score === 'number'
        ? chunk.merge_score
        : typeof chunk.best_rerank_score === 'number'
          ? chunk.best_rerank_score
          : null;
  const score = rawScore !== null ? `score ${rawScore.toFixed(3)}` : null;
  const text = isBackendMerged
    ? chunk.document || chunk.text || chunk.content || JSON.stringify(chunk)
    : chunk.text || chunk.content || chunk.passage || chunk.document || JSON.stringify(chunk);
  return {
    title: page !== undefined && page !== null && page !== '' ? `${doc} · p.${page}` : doc,
    score,
    text,
  };
}

function StatusBadge({ status }) {
  if (!status) return null;
  const norm = String(status).toLowerCase();
  if (norm === 'conflict') {
    return <span className="status-pill conflict">Conflict</span>;
  }
  if (norm === 'refuse' || norm === 'refused') {
    return <span className="status-pill refuse">Not in corpus</span>;
  }
  if (norm === 'answer' || norm === 'generated') {
    return <span className="status-pill answer">Generated</span>;
  }
  if (norm === 'invalid_citations') {
    return <span className="status-pill refuse">Invalid citations</span>;
  }
  if (norm === 'retrieved_captions') {
    return <span className="status-pill refuse">Retrieved captions</span>;
  }
  if (norm === 'cancelled' || norm === 'interrupted') {
    return <span className="status-pill refuse">{norm === 'cancelled' ? 'Stopped' : 'Interrupted'}</span>;
  }
  return <span className="status-pill refuse">{status}</span>;
}

function AssistantMessage({ message, settings, onZoomImage }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content || '');
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore
    }
  };

  const hasCitations = message.citations?.length > 0;
  const hasChunks = message.chunks?.length > 0;
  const hasImages = message.answerImages?.length > 0;
  const hasFigures = message.figures?.length > 0;

  return (
    <div className="message-row assistant">
      <div className="assistant-avatar" aria-hidden="true">
        <SparkleIcon size={16} />
      </div>

      <div className="assistant-message-wrap">
        <div className={`assistant-card ${message.isError ? 'error' : ''}`}>
          {!message.isError && (
            <div className="assistant-header-row">
              <span className="assistant-name">
                {message.rawMeta?.source === 'gemma'
                  ? message.rawMeta.model || 'Gemma 128K'
                  : 'RAG Assistant'}
              </span>
              <StatusBadge status={message.status} />
            </div>
          )}

          {message.isPending && !message.content ? (
            <div className="typing-row">
              <span className="typing-dot" />
              <span className="typing-dot" />
              <span className="typing-dot" />
              <span style={{ marginLeft: 4 }}>Generating response…</span>
            </div>
          ) : message.isError ? (
            <div>
              <div className="error-title">
                <AlertIcon size={15} />
                <span>Request failed</span>
              </div>
              <p className="error-body">{message.content}</p>
              {message.commandHint && (
                <div className="error-cmd">{message.commandHint}</div>
              )}
            </div>
          ) : (
            <MarkdownText content={message.content} />
          )}

          {!message.isError && (hasImages || hasCitations || hasChunks || hasFigures) && (
            <div className="meta-sections">
              {hasImages && (
                <Disclosure
                  label="Source Figures & Crops"
                  count={message.answerImages.length}
                  defaultOpen
                >
                  <div className="figure-grid">
                    {message.answerImages.map((img, idx) => (
                      <AuthenticatedImage
                        key={img.url || idx}
                        item={img}
                        settings={settings}
                        onZoom={onZoomImage}
                      />
                    ))}
                  </div>
                </Disclosure>
              )}

              {hasCitations && (
                <Disclosure
                  label="Citations"
                  count={message.citations.length}
                  defaultOpen
                >
                  <div className="citation-list">
                    {message.citations.map((cite, idx) => (
                      <span key={idx} className="citation-chip">
                        <FileTextIcon size={12} />
                        <span>{formatCitation(cite)}</span>
                      </span>
                    ))}
                  </div>
                </Disclosure>
              )}

              {hasChunks && (
                <Disclosure label="Retrieved Chunks" count={message.chunks.length}>
                  {message.chunks.map((chunk, idx) => {
                    const parsed = formatChunkMeta(chunk, idx);
                    return (
                      <div key={idx} className="chunk-item">
                        <div className="chunk-head">
                          <span>{parsed.title}</span>
                          {parsed.score && <span>{parsed.score}</span>}
                        </div>
                        <div className="chunk-text">{parsed.text}</div>
                      </div>
                    );
                  })}
                </Disclosure>
              )}

              {hasFigures && !hasImages && (
                <Disclosure label="Figure Metadata" count={message.figures.length}>
                  {message.figures.map((fig, idx) => (
                    <div key={idx} className="chunk-item">
                      <div className="chunk-text">
                        {typeof fig === 'string'
                          ? fig
                          : fig.caption || fig.label || JSON.stringify(fig)}
                      </div>
                    </div>
                  ))}
                </Disclosure>
              )}
            </div>
          )}
        </div>

        {!message.isPending && (
          <div className="assistant-actions">
            <span>{formatTime(message.createdAt)}</span>

            {!message.isError && message.content && (
              <button
                type="button"
                className="micro-btn"
                onClick={handleCopy}
                title="Copy answer"
              >
                {copied ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
            )}

            {message.traceId && (
              <a
                className="trace-pill"
                href={settings.phoenixUrl || 'http://127.0.0.1:6006'}
                target="_blank"
                rel="noreferrer"
                title={`Open Phoenix (${settings.phoenixProject || 'Rag_eval'}) — Trace ID: ${message.traceId}`}
              >
                <span>trace:{message.traceId.slice(0, 12)}</span>
                <ExternalLinkIcon size={11} />
              </a>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default function MessageList({
  messages,
  settings,
  onZoomImage,
  children,
}) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages.length, messages[messages.length - 1]?.content]);

  return (
    <div className="messages-scroll">
      <div className="messages-inner">
        {messages.length === 0 ? (
          children
        ) : (
          messages.map((msg) => {
            if (msg.role === 'user') {
              return (
                <div key={msg.id} className="message-row user">
                  <div className="user-message-wrap">
                    <div className="user-bubble">
                      {msg.image?.dataUrl && (
                        <button
                          type="button"
                          className="user-image-attachment"
                          onClick={() =>
                            onZoomImage({
                              src: msg.image.dataUrl,
                              title: msg.image.name || 'Attached image',
                            })
                          }
                          title="Click to enlarge image"
                        >
                          <img
                            src={msg.image.dataUrl}
                            alt={msg.image.name || 'User attachment'}
                          />
                        </button>
                      )}
                      {msg.content && <div>{msg.content}</div>}
                      {!msg.image?.dataUrl && msg.image?.name && (
                        <div
                          style={{
                            fontSize: 12,
                            color: 'var(--user-bubble-muted)',
                            marginBottom: msg.content ? 6 : 0,
                          }}
                        >
                          Attached image: {msg.image.name} ({msg.image.formatLabel || 'IMG'})
                        </div>
                      )}
                    </div>
                    <div className="message-meta-line">
                      <span>You</span>
                      <span>·</span>
                      <span>{formatTime(msg.createdAt)}</span>
                    </div>
                  </div>
                </div>
              );
            }

            return (
              <AssistantMessage
                key={msg.id}
                message={msg}
                settings={settings}
                onZoomImage={onZoomImage}
              />
            );
          })
        )}
        <div ref={bottomRef} style={{ height: 4 }} />
      </div>
    </div>
  );
}
