import React from 'react';
import {
  SidebarIcon,
  RefreshIcon,
  SunIcon,
  MoonIcon,
  PlusIcon,
} from './Icons.jsx';

export default function ChatHeader({
  title,
  sidebarOpen,
  onToggleSidebar,
  mode,
  gemmaModel,
  theme,
  onToggleTheme,
  hasMessages,
  resettingSession,
  onResetSession,
  onNewChat,
}) {
  const modeLabel =
    mode === 'rag' ? 'RAG Pipeline' : gemmaModel || 'Gemma 128K';

  return (
    <header className="chat-header">
      <div className="header-left">
        <button
          type="button"
          className="icon-btn"
          onClick={onToggleSidebar}
          aria-label={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
          title={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
        >
          <SidebarIcon size={18} />
        </button>

        <div className="header-title-wrap">
          <h1 className="header-title">{title || 'New chat'}</h1>
          <span className="mode-badge" title="Active backend mode">
            <span className="mode-dot" />
            <span>{modeLabel}</span>
          </span>
        </div>
      </div>

      <div className="header-right">
        {hasMessages && mode === 'rag' && (
          <button
            type="button"
            className="header-action-btn"
            onClick={onResetSession}
            disabled={resettingSession}
            title="Clear the server-side conversation pair for this session"
          >
            <RefreshIcon size={14} />
            <span className="header-action-label">
              {resettingSession ? 'Resetting…' : 'Reset session'}
            </span>
          </button>
        )}

        <button
          type="button"
          className="header-action-btn"
          onClick={onNewChat}
          title="Start a new chat"
        >
          <PlusIcon size={14} />
          <span className="header-action-label">New chat</span>
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
        >
          {theme === 'dark' ? <SunIcon size={17} /> : <MoonIcon size={17} />}
        </button>
      </div>
    </header>
  );
}
