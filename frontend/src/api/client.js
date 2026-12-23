/**
 * API client supporting both:
 * 1) Full RAG HTTP API (POST /query, POST /reset-session, authenticated answer_images[].url)
 * 2) Direct Local Gemma 128K OpenAI-compatible endpoint (/v1/chat/completions, /v1/models, /props)
 */

function stripTrailingSlash(url = '') {
  return url.trim().replace(/\/+$/, '');
}

/**
 * Resolve the effective base URL for the RAG API.
 */
export function getRagBaseUrl(settings) {
  if (settings.useDevProxy && import.meta.env.DEV) {
    return '/api/rag';
  }
  return stripTrailingSlash(settings.ragBaseUrl || 'http://127.0.0.1:8000');
}

/**
 * Resolve the effective root URL (without /v1) for the local Gemma llama.cpp server.
 */
export function getGemmaRootUrl(settings) {
  if (settings.useDevProxy && import.meta.env.DEV) {
    return '/api/gemma';
  }
  const base = stripTrailingSlash(settings.gemmaBaseUrl || 'http://127.0.0.1:1235/v1');
  return base.replace(/\/v1$/i, '');
}

/**
 * Resolve an answer_images[].url path against the RAG API base URL.
 */
export function resolveRagAssetUrl(rawUrl, settings) {
  if (!rawUrl) return '';
  if (/^https?:\/\//i.test(rawUrl) || /^data:/i.test(rawUrl) || /^blob:/i.test(rawUrl)) {
    return rawUrl;
  }
  const base = getRagBaseUrl(settings);
  const path = rawUrl.startsWith('/') ? rawUrl : `/${rawUrl}`;
  return `${base}${path}`;
}

/**
 * Build an AbortSignal that triggers on either an external signal or timeout.
 */
function createTimedAbort(timeoutSeconds, externalSignal) {
  const controller = new AbortController();
  let timedOut = false;
  const ms = Math.max(5, Number(timeoutSeconds) || 180) * 1000;

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort(new Error('timeout'));
  }, ms);

  const onExternalAbort = () => {
    controller.abort(externalSignal?.reason || new Error('aborted'));
  };

  if (externalSignal) {
    if (externalSignal.aborted) {
      onExternalAbort();
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    wasTimedOut: () => timedOut,
    cleanup: () => {
      clearTimeout(timer);
      if (externalSignal) {
        externalSignal.removeEventListener('abort', onExternalAbort);
      }
    },
  };
}

function buildRagHeaders(settings) {
  const headers = {
    'Content-Type': 'application/json',
  };
  if (settings.apiKey && settings.apiKey.trim()) {
    headers['X-API-Key'] = settings.apiKey.trim();
  }
  return headers;
}

/**
 * Fetch an image crop from the RAG API using the configured X-API-Key header.
 */
export async function fetchAuthorizedImageBlobUrl(rawUrl, settings, signal) {
  const base = new URL(getRagBaseUrl(settings), window.location.href);
  const url = new URL(resolveRagAssetUrl(rawUrl, settings), window.location.href);
  const assetPath = base.pathname.replace(/\/+$/, '') + '/images/';
  if (url.origin !== base.origin || !url.pathname.startsWith(assetPath)) {
    throw new Error('Figure URL is outside the configured RAG image endpoint.');
  }
  const headers = {};
  if (settings.apiKey && settings.apiKey.trim()) {
    headers['X-API-Key'] = settings.apiKey.trim();
  }
  const response = await fetch(url, { headers, signal, redirect: 'error' });
  if (!response.ok) {
    throw new Error(`Failed to fetch image (${response.status})`);
  }
  const blob = await response.blob();
  if (blob.type !== 'image/png') {
    throw new Error('RAG image endpoint did not return a PNG.');
  }
  return URL.createObjectURL(blob);
}

/**
 * Send a query to the RAG HTTP API (`POST /query`).
 */
export async function queryRagApi({ query, image, sessionId, settings, signal }) {
  const url = `${getRagBaseUrl(settings)}/query`;
  const body = {
    query,
    session_id: sessionId,
    generate_answer: Boolean(settings.generateAnswer),
  };

  if (image?.base64) {
    body.image_base64 = image.base64;
  }

  const timed = createTimedAbort(settings.timeoutSeconds, signal);
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: buildRagHeaders(settings),
      body: JSON.stringify(body),
      signal: timed.signal,
    });

    if (!response.ok) {
      let detail = '';
      try {
        const errJson = await response.json();
        detail = errJson.detail || errJson.error || errJson.message || JSON.stringify(errJson);
        if (Array.isArray(detail)) {
          detail = detail.map((item) => item.msg || String(item)).join('; ');
        }
      } catch {
        detail = await response.text().catch(() => '');
      }
      const err = new Error(
        `RAG API returned HTTP ${response.status}${detail ? `: ${detail}` : ''}`
      );
      err.status = response.status;
      throw err;
    }

    const data = await response.json();
    return normalizeRagResponse(data, settings);
  } catch (err) {
    if (timed.wasTimedOut()) {
      const timeoutErr = new Error(
        `Request timed out after ${settings.timeoutSeconds}s. Increase Timeout (LOCAL_LLM_TIMEOUT) in Settings for long generations.`
      );
      timeoutErr.kind = 'timeout';
      throw timeoutErr;
    }
    if (signal?.aborted) {
      const cancelErr = new Error('Generation stopped by user.');
      cancelErr.name = 'AbortError';
      throw cancelErr;
    }
    if (err instanceof TypeError) {
      const netErr = new Error(
        `Could not reach the RAG API at ${settings.ragBaseUrl}. Make sure the server is running and CORS/proxy settings are configured.`
      );
      netErr.kind = 'network';
      netErr.commandHint =
        "python -m backend.api.run_server --serve --port 8000";
      throw netErr;
    }
    throw err;
  } finally {
    timed.cleanup();
  }
}

/**
 * Probe the RAG HTTP API (/health).
 */
export async function checkRagHealth(settings) {
  const url = `${getRagBaseUrl(settings)}/health`;
  const timed = createTimedAbort(10);
  try {
    const response = await fetch(url, { signal: timed.signal });
    if (!response.ok) {
      throw new Error(`RAG API /health returned HTTP ${response.status}.`);
    }
    return await response.json();
  } catch (err) {
    if (timed.wasTimedOut()) {
      throw new Error('Connection timed out while checking RAG API.');
    }
    throw new Error(
      `Cannot connect to RAG API at ${settings.ragBaseUrl}. Start it with: python -m backend.api.run_server --serve --port 8000`
    );
  } finally {
    timed.cleanup();
  }
}

/**
 * Normalize slightly varying response shapes from the RAG API into one UI model.
 */
function normalizeRagResponse(data, settings) {
  const answer =
    data.answer ??
    data.generated_answer ??
    data.response ??
    data.text ??
    (settings.generateAnswer
      ? ''
      : 'Retrieval completed (answer generation is turned off in Settings).');

  const rawChunks =
    data.merged_chunks ??
    data.text_chunks ??
    data.chunks ??
    data.passages ??
    data.retrieved_chunks ??
    [];

  let rawCitations = data.citations;
  if (!Array.isArray(rawCitations) && data.citation_map && typeof data.citation_map === 'object') {
    rawCitations = Object.entries(data.citation_map)
      .sort(([a], [b]) => Number(a) - Number(b))
      .map(([id, meta]) => ({
        citation_id: Number(id),
        ...(typeof meta === 'object' && meta !== null ? meta : { source_file: String(meta) }),
      }));
  }

  const rawFigures = data.figures ?? data.image_hits ?? [];
  const rawImages = data.answer_images ?? [];
  const traceId = data.trace_id ?? data.phoenix_trace_id ?? data.otel_trace_id ?? null;

  return {
    content: typeof answer === 'string' && answer.trim()
      ? answer
      : (settings.generateAnswer
          ? 'No generated answer was returned. Check the evidence below.'
          : 'Retrieval completed. Answer generation is off.'),
    status: data.status || data.answer_mode || null,
    chunks: Array.isArray(rawChunks) ? rawChunks : [],
    citations: Array.isArray(rawCitations) ? rawCitations : [],
    figures: Array.isArray(rawFigures) ? rawFigures : [],
    answerImages: Array.isArray(rawImages) ? rawImages : [],
    traceId: traceId ? String(traceId) : null,
    rawMeta: {
      source: 'rag',
      sessionId: data.session_id || null,
      answerMode: data.answer_mode || null,
      inputModality: data.input_modality || null,
      timingsMs: data.timings_ms || null,
    },
  };
}

/**
 * Reset the server-side conversational session (`POST /reset-session`).
 */
export async function resetRagSession({ sessionId, settings }) {
  const url = `${getRagBaseUrl(settings)}/reset-session`;
  const timed = createTimedAbort(20);
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: buildRagHeaders(settings),
      body: JSON.stringify({ session_id: sessionId }),
      signal: timed.signal,
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} from /reset-session`);
    }
    return await response.json().catch(() => ({ ok: true }));
  } finally {
    timed.cleanup();
  }
}

/**
 * Probe the local Gemma 128K endpoint (/props and /v1/models).
 */
export async function testGemmaConnection(settings) {
  const root = getGemmaRootUrl(settings);
  const timed = createTimedAbort(10);
  try {
    const [propsRes, modelsRes] = await Promise.all([
      fetch(`${root}/props`, { signal: timed.signal }),
      fetch(`${root}/v1/models`, { signal: timed.signal }),
    ]);

    let contextSize = null;
    if (propsRes.ok) {
      const props = await propsRes.json();
      contextSize = props?.default_generation_settings?.n_ctx ?? null;
    }

    let models = [];
    if (modelsRes.ok) {
      const modelData = await modelsRes.json();
      models = Array.isArray(modelData?.data)
        ? modelData.data.map((m) => m.id).filter(Boolean)
        : [];
    }

    if (!propsRes.ok && !modelsRes.ok) {
      throw new Error(`Gemma server returned HTTP ${modelsRes.status || propsRes.status}.`);
    }

    return {
      ok: true,
      contextSize,
      models,
    };
  } catch (err) {
    if (timed.wasTimedOut()) {
      throw new Error('Connection timed out while checking Gemma server.');
    }
    throw new Error(
      `Cannot connect to ${settings.gemmaBaseUrl}. Start it with .\\scripts\\serve_gemma_128k.ps1 from G:\\RAG_SYSTEM.`
    );
  } finally {
    timed.cleanup();
  }
}

/**
 * Build OpenAI-compatible message history for direct Gemma chat completions.
 */
function buildGemmaMessages(history, currentQuery, currentImage, systemPrompt) {
  const messages = [];

  if (systemPrompt && systemPrompt.trim()) {
    messages.push({ role: 'system', content: systemPrompt.trim() });
  }

  for (const msg of history) {
    if (msg.isError || msg.isPending) continue;
    if (msg.role === 'user') {
      messages.push({
        role: 'user',
        content: msg.image?.dataUrl
          ? [
              ...(msg.content ? [{ type: 'text', text: msg.content }] : []),
              { type: 'image_url', image_url: { url: msg.image.dataUrl } },
            ]
          : msg.content || '',
      });
    } else if (msg.role === 'assistant' && msg.content) {
      messages.push({ role: 'assistant', content: msg.content });
    }
  }

  messages.push({
    role: 'user',
    content: currentImage?.dataUrl
      ? [
          ...(currentQuery ? [{ type: 'text', text: currentQuery }] : []),
          { type: 'image_url', image_url: { url: currentImage.dataUrl } },
        ]
      : currentQuery,
  });

  return messages;
}

/**
 * Send a chat completion request directly to local Gemma 128K endpoint.
 */
export async function queryGemmaDirect({
  history,
  query,
  image,
  settings,
  signal,
  onDelta,
}) {
  const root = getGemmaRootUrl(settings);
  const url = `${root}/v1/chat/completions`;
  const shouldStream = Boolean(settings.streamGemma && typeof onDelta === 'function');

  const payload = {
    model: settings.gemmaModel || 'google/gemma-4-e4b',
    messages: buildGemmaMessages(history, query, image, settings.systemPrompt),
    max_tokens: Number(settings.maxTokens) || 1024,
    stream: shouldStream,
  };

  const timed = createTimedAbort(settings.timeoutSeconds, signal);
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: timed.signal,
    });

    if (!response.ok) {
      const detail = await response.text().catch(() => '');
      throw new Error(
        `Gemma endpoint returned HTTP ${response.status}${detail ? `: ${detail}` : ''}`
      );
    }

    if (shouldStream && response.body) {
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let fullText = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith('data:')) continue;
          const payloadStr = line.slice(5).trim();
          if (!payloadStr || payloadStr === '[DONE]') continue;
          try {
            const chunk = JSON.parse(payloadStr);
            const delta = chunk?.choices?.[0]?.delta?.content;
            if (delta) {
              fullText += delta;
              onDelta(fullText);
            }
          } catch {
            // Skip malformed SSE line
          }
        }
      }

      return {
        content: fullText,
        status: null,
        chunks: [],
        citations: [],
        figures: [],
        answerImages: [],
        traceId: null,
        rawMeta: { source: 'gemma', model: payload.model },
      };
    }

    const data = await response.json();
    const content = data?.choices?.[0]?.message?.content ?? '';
    return {
      content,
      status: null,
      chunks: [],
      citations: [],
      figures: [],
      answerImages: [],
      traceId: null,
      rawMeta: {
        source: 'gemma',
        model: data?.model || payload.model,
        usage: data?.usage || null,
      },
    };
  } catch (err) {
    if (timed.wasTimedOut()) {
      const timeoutErr = new Error(
        `Request timed out after ${settings.timeoutSeconds}s. Increase Timeout (LOCAL_LLM_TIMEOUT) in Settings for long generations.`
      );
      timeoutErr.kind = 'timeout';
      throw timeoutErr;
    }
    if (signal?.aborted) {
      const cancelErr = new Error('Generation stopped by user.');
      cancelErr.name = 'AbortError';
      throw cancelErr;
    }
    if (err instanceof TypeError) {
      const netErr = new Error(
        `Could not reach the Gemma server at ${settings.gemmaBaseUrl}. Start it from G:\\RAG_SYSTEM first.`
      );
      netErr.kind = 'network';
      netErr.commandHint = '.\\scripts\\serve_gemma_128k.ps1';
      throw netErr;
    }
    throw err;
  } finally {
    timed.cleanup();
  }
}
