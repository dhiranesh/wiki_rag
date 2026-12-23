import React, { useMemo, useState } from 'react';
import {
  PlusIcon,
  HistoryIcon,
  SettingsIcon,
  SearchIcon,
  TrashIcon,
  CloseIcon,
  SparkleIcon,
  EyeIcon,
  EyeOffIcon,
  CopyIcon,
  CheckIcon,
  RefreshIcon,
} from './Icons.jsx';
import { groupConversationsByDate } from '../utils/storage.js';
import { checkRagHealth, testGemmaConnection } from '../api/client.js';

export default function Sidebar({
  open,
  activeTab,
  onTabChange,
  onCloseMobile,
  conversations,
  activeConversationId,
  activeSessionId,
  onSelectConversation,
  onNewChat,
  onDeleteConversation,
  onClearHistory,
  settings,
  onUpdateSettings,
  onResetSettings,
  onResetSession,
  resettingSession,
}) {
  const [search, setSearch] = useState('');
  const [showApiKey, setShowApiKey] = useState(false);
  const [copiedSession, setCopiedSession] = useState(false);
  const [testingRag, setTestingRag] = useState(false);
  const [ragStatus, setRagStatus] = useState(null);
  const [testingGemma, setTestingGemma] = useState(false);
  const [gemmaStatus, setGemmaStatus] = useState(null);

  const grouped = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = q
      ? conversations.filter((c) => {
          if ((c.title || '').toLowerCase().includes(q)) return true;
          return c.messages.some((m) =>
            (m.content || '').toLowerCase().includes(q)
          );
        })
      : conversations;
    return groupConversationsByDate(filtered);
  }, [conversations, search]);

  const handleCopySession = async () => {
    if (!activeSessionId) return;
    try {
      await navigator.clipboard.writeText(activeSessionId);
      setCopiedSession(true);
      setTimeout(() => setCopiedSession(false), 1600);
    } catch {
      // Ignore clipboard error
    }
  };

  const handleTestRag = async () => {
    setTestingRag(true);
    setRagStatus(null);
    try {
      const res = await checkRagHealth(settings);
      const counts =
        res.dense_records !== null && res.dense_records !== undefined
          ? `Dense: ${Number(res.dense_records).toLocaleString()} · Sparse: ${Number(res.sparse_records ?? 0).toLocaleString()}`
          : 'DB counts unavailable';
      const phoenix = res.phoenix_active ? 'Phoenix: active' : 'Phoenix: off';
      setRagStatus({
        ok: res.status === 'ok',
        message: `Status: ${res.status} · ${counts} · ${phoenix}`,
      });
    } catch (err) {
      setRagStatus({ ok: false, message: err.message });
    } finally {
      setTestingRag(false);
    }
  };

  const handleTestGemma = async () => {
    setTestingGemma(true);
    setGemmaStatus(null);
    try {
      const res = await testGemmaConnection(settings);
      const ctxLabel = res.contextSize
        ? `Context: ${Number(res.contextSize).toLocaleString()} tokens`
        : 'Context size unavailable';
      const modelLabel =
        res.models.length > 0 ? `Models: ${res.models.join(', ')}` : 'Connected';
      setGemmaStatus({ ok: true, message: `${modelLabel} · ${ctxLabel}` });
    } catch (err) {
      setGemmaStatus({ ok: false, message: err.message });
    } finally {
      setTestingGemma(false);
    }
  };

  return (
    <>
      {open && (
        <div
          className="sidebar-backdrop"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      <aside className={`sidebar ${open ? '' : 'collapsed'}`} aria-label="Sidebar">
        <div className="sidebar-inner">
          <div className="sidebar-top">
            <div className="sidebar-brand">
              <div className="brand-mark">
                <SparkleIcon size={15} />
              </div>
              <span>RAG Workbench</span>
            </div>
            <button
              type="button"
              className="icon-btn"
              onClick={onCloseMobile}
              aria-label="Collapse sidebar"
              title="Collapse sidebar"
            >
              <CloseIcon size={16} />
            </button>
          </div>

          <div className="sidebar-new-chat">
            <button type="button" className="btn-new-chat" onClick={onNewChat}>
              <PlusIcon size={16} />
              <span>New chat</span>
            </button>
          </div>

          <div className="sidebar-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'history'}
              className={`sidebar-tab ${activeTab === 'history' ? 'active' : ''}`}
              onClick={() => onTabChange('history')}
            >
              <HistoryIcon size={14} />
              <span>History</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'settings'}
              className={`sidebar-tab ${activeTab === 'settings' ? 'active' : ''}`}
              onClick={() => onTabChange('settings')}
            >
              <SettingsIcon size={14} />
              <span>Settings</span>
            </button>
          </div>

          <div className="sidebar-scroll">
            {activeTab === 'history' ? (
              <div>
                <div className="history-search-wrap">
                  <SearchIcon size={14} className="history-search-icon" />
                  <input
                    type="text"
                    className="history-search"
                    placeholder="Search chats..."
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                  />
                </div>

                {grouped.length === 0 ? (
                  <div className="history-empty">
                    {search.trim()
                      ? 'No conversations match your search.'
                      : 'Your conversations will appear here.'}
                  </div>
                ) : (
                  grouped.map((group) => (
                    <div key={group.label} className="history-group">
                      <div className="history-group-label">{group.label}</div>
                      {group.items.map((conv) => (
                        <div
                          key={conv.id}
                          className={`history-item ${
                            conv.id === activeConversationId ? 'active' : ''
                          }`}
                          role="button"
                          tabIndex={0}
                          onClick={() => onSelectConversation(conv.id)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              onSelectConversation(conv.id);
                            }
                          }}
                        >
                          <div className="history-item-content">
                            <div className="history-item-title">
                              {conv.title || 'New chat'}
                            </div>
                            <div className="history-item-meta">
                              <span>
                                {conv.messages.length}{' '}
                                {conv.messages.length === 1 ? 'msg' : 'msgs'}
                              </span>
                            </div>
                          </div>
                          <button
                            type="button"
                            className="history-delete-btn"
                            aria-label={`Delete ${conv.title}`}
                            title="Delete conversation"
                            onClick={(e) => {
                              e.stopPropagation();
                              onDeleteConversation(conv.id);
                            }}
                          >
                            <TrashIcon size={14} />
                          </button>
                        </div>
                      ))}
                    </div>
                  ))
                )}
              </div>
            ) : (
              <div>
                {/* Backend Mode */}
                <section className="settings-section">
                  <h3 className="settings-section-title">Backend Mode</h3>
                  <div className="mode-segmented">
                    <button
                      type="button"
                      className={`mode-btn ${
                        settings.mode === 'rag' ? 'active' : ''
                      }`}
                      onClick={() => onUpdateSettings({ mode: 'rag' })}
                    >
                      RAG API
                    </button>
                    <button
                      type="button"
                      className={`mode-btn ${
                        settings.mode === 'gemma' ? 'active' : ''
                      }`}
                      onClick={() => onUpdateSettings({ mode: 'gemma' })}
                    >
                      Gemma 128K
                    </button>
                  </div>
                  <p className="field-hint">
                    {settings.mode === 'rag'
                      ? 'Sends queries to POST /query with retrieval, citations, figure crops, and Phoenix tracing.'
                      : 'Talks directly to the local llama.cpp OpenAI-compatible server on port 1235.'}
                  </p>
                </section>

                {/* RAG API Settings */}
                <section className="settings-section">
                  <h3 className="settings-section-title">RAG HTTP API</h3>

                  <div className="field">
                    <label className="field-label" htmlFor="rag-url">
                      API Base URL
                    </label>
                    <input
                      id="rag-url"
                      type="text"
                      className="field-input mono"
                      value={settings.ragBaseUrl}
                      onChange={(e) =>
                        onUpdateSettings({ ragBaseUrl: e.target.value })
                      }
                      placeholder="http://127.0.0.1:8000"
                    />
                  </div>

                  <div className="field">
                    <label className="field-label" htmlFor="rag-api-key">
                      X-API-Key (optional)
                    </label>
                    <div className="input-with-btn">
                      <input
                        id="rag-api-key"
                        type={showApiKey ? 'text' : 'password'}
                        className="field-input mono"
                        value={settings.apiKey}
                        onChange={(e) =>
                          onUpdateSettings({ apiKey: e.target.value })
                        }
                        placeholder="Leave blank if auth disabled"
                        autoComplete="off"
                      />
                      <button
                        type="button"
                        className="input-inline-btn"
                        onClick={() => setShowApiKey((v) => !v)}
                        aria-label={showApiKey ? 'Hide API key' : 'Show API key'}
                      >
                        {showApiKey ? <EyeOffIcon size={14} /> : <EyeIcon size={14} />}
                      </button>
                    </div>
                  </div>

                  <label className="toggle-row">
                    <span>Generate answer</span>
                    <input
                      type="checkbox"
                      checked={Boolean(settings.generateAnswer)}
                      onChange={(e) =>
                        onUpdateSettings({ generateAnswer: e.target.checked })
                      }
                    />
                  </label>

                  <div className="field">
                    <label className="field-label" htmlFor="timeout-sec">Request timeout (s)</label>
                    <input
                      id="timeout-sec"
                      type="number"
                      min={10}
                      max={3600}
                      className="field-input mono"
                      value={settings.timeoutSeconds}
                      onChange={(e) => onUpdateSettings({ timeoutSeconds: Number(e.target.value) || 1800 })}
                    />
                  </div>

                  {import.meta.env.DEV && (
                    <label className="toggle-row">
                      <span>Use Vite dev proxy (avoids CORS)</span>
                      <input
                        type="checkbox"
                        checked={Boolean(settings.useDevProxy)}
                        onChange={(e) =>
                          onUpdateSettings({ useDevProxy: e.target.checked })
                        }
                      />
                    </label>
                  )}

                  <div className="field" style={{ marginTop: 8 }}>
                    <div className="field-label">
                      <span>Active Session ID</span>
                    </div>
                    <div className="session-pill">
                      <span title={activeSessionId}>{activeSessionId || '—'}</span>
                      <button
                        type="button"
                        className="input-inline-btn"
                        style={{ position: 'static' }}
                        onClick={handleCopySession}
                        title="Copy session ID"
                        aria-label="Copy session ID"
                      >
                        {copiedSession ? <CheckIcon size={13} /> : <CopyIcon size={13} />}
                      </button>
                    </div>
                  </div>

                  <button
                    type="button"
                    className="btn-secondary"
                    style={{ marginTop: 8 }}
                    onClick={handleTestRag}
                    disabled={testingRag}
                  >
                    {testingRag ? 'Checking…' : 'Check /health'}
                  </button>

                  {ragStatus && (
                    <div
                      className={`status-banner ${ragStatus.ok ? 'ok' : 'err'}`}
                    >
                      {ragStatus.message}
                    </div>
                  )}

                  <button
                    type="button"
                    className="btn-secondary"
                    style={{ marginTop: 8 }}
                    onClick={onResetSession}
                    disabled={resettingSession}
                  >
                    <RefreshIcon size={13} />
                    <span>
                      {resettingSession
                        ? 'Resetting session…'
                        : 'POST /reset-session'}
                    </span>
                  </button>
                </section>

                {/* Gemma 128K Direct Settings */}
                <section className="settings-section">
                  <h3 className="settings-section-title">Local Gemma 128K</h3>

                  <div className="field">
                    <label className="field-label" htmlFor="gemma-url">
                      OpenAI Base URL
                    </label>
                    <input
                      id="gemma-url"
                      type="text"
                      className="field-input mono"
                      value={settings.gemmaBaseUrl}
                      onChange={(e) =>
                        onUpdateSettings({ gemmaBaseUrl: e.target.value })
                      }
                      placeholder="http://127.0.0.1:1235/v1"
                    />
                  </div>

                  <div className="field">
                    <label className="field-label" htmlFor="gemma-model">
                      Model ID
                    </label>
                    <input
                      id="gemma-model"
                      type="text"
                      className="field-input mono"
                      value={settings.gemmaModel}
                      onChange={(e) =>
                        onUpdateSettings({ gemmaModel: e.target.value })
                      }
                      placeholder="google/gemma-4-e4b"
                    />
                  </div>

                  <div className="field-row-inline field">
                    <div>
                      <label className="field-label" htmlFor="max-tokens">
                        max_tokens
                      </label>
                      <input
                        id="max-tokens"
                        type="number"
                        min={16}
                        max={32768}
                        className="field-input mono"
                        value={settings.maxTokens}
                        onChange={(e) =>
                          onUpdateSettings({
                            maxTokens: Number(e.target.value) || 1024,
                          })
                        }
                      />
                    </div>
                  </div>

                  <label className="toggle-row">
                    <span>Stream response (SSE)</span>
                    <input
                      type="checkbox"
                      checked={Boolean(settings.streamGemma)}
                      onChange={(e) =>
                        onUpdateSettings({ streamGemma: e.target.checked })
                      }
                    />
                  </label>

                  <div className="field" style={{ marginTop: 8 }}>
                    <label className="field-label" htmlFor="sys-prompt">
                      System Prompt (Direct mode)
                    </label>
                    <textarea
                      id="sys-prompt"
                      className="field-textarea"
                      value={settings.systemPrompt}
                      onChange={(e) =>
                        onUpdateSettings({ systemPrompt: e.target.value })
                      }
                    />
                  </div>

                  <button
                    type="button"
                    className="btn-secondary"
                    style={{ marginTop: 8 }}
                    onClick={handleTestGemma}
                    disabled={testingGemma}
                  >
                    {testingGemma ? 'Checking…' : 'Check /props & /v1/models'}
                  </button>

                  {gemmaStatus && (
                    <div
                      className={`status-banner ${gemmaStatus.ok ? 'ok' : 'err'}`}
                    >
                      {gemmaStatus.message}
                    </div>
                  )}
                </section>

                {/* Phoenix Observability */}
                <section className="settings-section">
                  <h3 className="settings-section-title">Phoenix Tracing</h3>

                  <div className="field">
                    <label className="field-label" htmlFor="phoenix-url">
                      Phoenix UI URL
                    </label>
                    <input
                      id="phoenix-url"
                      type="text"
                      className="field-input mono"
                      value={settings.phoenixUrl}
                      onChange={(e) =>
                        onUpdateSettings({ phoenixUrl: e.target.value })
                      }
                      placeholder="http://127.0.0.1:6006"
                    />
                  </div>

                  <div className="field">
                    <label className="field-label" htmlFor="phoenix-project">
                      Project Name
                    </label>
                    <input
                      id="phoenix-project"
                      type="text"
                      className="field-input mono"
                      value={settings.phoenixProject}
                      onChange={(e) =>
                        onUpdateSettings({ phoenixProject: e.target.value })
                      }
                      placeholder="Rag_eval"
                    />
                  </div>
                </section>

                <button
                  type="button"
                  className="btn-secondary"
                  onClick={onResetSettings}
                >
                  Restore default settings
                </button>
              </div>
            )}
          </div>

          {activeTab === 'history' && conversations.length > 0 && (
            <div className="sidebar-footer">
              <button
                type="button"
                className="btn-danger-ghost"
                onClick={onClearHistory}
              >
                <TrashIcon size={14} />
                <span>Clear all history</span>
              </button>
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
