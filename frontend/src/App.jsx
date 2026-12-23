import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import Sidebar from './components/Sidebar.jsx';
import ChatHeader from './components/ChatHeader.jsx';
import MessageList from './components/MessageList.jsx';
import WelcomeState from './components/WelcomeState.jsx';
import MessageInput from './components/MessageInput.jsx';
import ImageModal from './components/ImageModal.jsx';
import {
  DEFAULT_SETTINGS,
  createNewConversation,
  createSessionId,
  loadConversations,
  loadSettings,
  loadTheme,
  saveConversations,
  saveSettings,
  saveTheme,
} from './utils/storage.js';
import {
  queryGemmaDirect,
  queryRagApi,
  resetRagSession,
} from './api/client.js';

function deriveTitle(text, image) {
  const cleaned = (text || '').trim().replace(/\s+/g, ' ');
  if (cleaned) {
    return cleaned.length > 48 ? `${cleaned.slice(0, 48)}…` : cleaned;
  }
  if (image?.name) {
    return `Image: ${image.name}`;
  }
  return 'New chat';
}

export default function App() {
  const [settings, setSettings] = useState(() => loadSettings());
  const [theme, setTheme] = useState(() => loadTheme());
  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth > 860 : true
  );
  const [sidebarTab, setSidebarTab] = useState('history');

  const [conversations, setConversations] = useState(() => {
    const saved = loadConversations();
    return saved.length > 0 ? saved.map((conversation) => ({
      ...conversation,
      messages: conversation.messages.map((message) => message.isPending ? {
        ...message,
        isPending: false,
        isError: false,
        status: 'interrupted',
        content: message.content || 'The page was reloaded before the response finished.',
      } : message),
    })) : [createNewConversation()];
  });

  const [activeId, setActiveId] = useState(() => {
    const saved = loadConversations();
    return saved.length > 0 ? saved[0].id : null;
  });

  const [inputText, setInputText] = useState('');
  const [attachedImage, setAttachedImage] = useState(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [resettingSession, setResettingSession] = useState(false);
  const [zoomImage, setZoomImage] = useState(null);
  const [notice, setNotice] = useState(null);

  const abortRef = useRef(null);
  const noticeTimerRef = useRef(null);

  // Ensure activeId always points to an existing conversation
  const activeConversation = useMemo(() => {
    const found = conversations.find((c) => c.id === activeId);
    return found || conversations[0] || null;
  }, [conversations, activeId]);

  useEffect(() => {
    if (!activeId && activeConversation?.id) {
      setActiveId(activeConversation.id);
    }
  }, [activeId, activeConversation]);

  // Persist settings, theme, and conversations
  useEffect(() => {
    saveSettings(settings);
  }, [settings]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    saveTheme(theme);
  }, [theme]);

  useEffect(() => {
    const nonEmpty = conversations.filter((c) => c.messages.length > 0);
    saveConversations(nonEmpty);
  }, [conversations]);

  const showNotice = useCallback((type, text) => {
    if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
    setNotice({ type, text });
    noticeTimerRef.current = setTimeout(() => setNotice(null), 4000);
  }, []);

  useEffect(() => {
    return () => {
      if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
      abortRef.current?.abort();
    };
  }, []);

  const handleUpdateSettings = useCallback((patch) => {
    setSettings((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleResetSettings = useCallback(() => {
    setSettings({ ...DEFAULT_SETTINGS });
    showNotice('ok', 'Settings restored to defaults.');
  }, [showNotice]);

  const handleNewChat = useCallback(() => {
    const existingEmpty = conversations.find((c) => c.messages.length === 0);
    if (existingEmpty) {
      setActiveId(existingEmpty.id);
    } else {
      const fresh = createNewConversation();
      setConversations((prev) => [fresh, ...prev]);
      setActiveId(fresh.id);
    }
    setInputText('');
    setAttachedImage(null);
    if (window.innerWidth <= 860) setSidebarOpen(false);
  }, [conversations]);

  const handleSelectConversation = useCallback(
    (id) => {
      setActiveId(id);
      setInputText('');
      setAttachedImage(null);
      if (window.innerWidth <= 860) setSidebarOpen(false);
    },
    []
  );

  const handleDeleteConversation = useCallback(
    (id) => {
      setConversations((prev) => {
        const remaining = prev.filter((c) => c.id !== id);
        if (remaining.length === 0) {
          const fresh = createNewConversation();
          setActiveId(fresh.id);
          return [fresh];
        }
        if (activeId === id) {
          setActiveId(remaining[0].id);
        }
        return remaining;
      });
    },
    [activeId]
  );

  const handleClearHistory = useCallback(() => {
    if (isGenerating) {
      abortRef.current?.abort();
      setIsGenerating(false);
    }
    const fresh = createNewConversation();
    setConversations([fresh]);
    setActiveId(fresh.id);
    showNotice('ok', 'Chat history cleared.');
  }, [isGenerating, showNotice]);

  const handleResetSession = useCallback(async () => {
    if (!activeConversation) return;
    setResettingSession(true);
    const oldSessionId = activeConversation.sessionId;
    const newSessionId = createSessionId();

    try {
      await resetRagSession({ sessionId: oldSessionId, settings });
      showNotice('ok', 'Server session reset successfully.');
    } catch (err) {
      showNotice(
        'err',
        `Could not reach POST /reset-session (${err.message}). Started a fresh local session ID.`
      );
    } finally {
      setConversations((prev) =>
        prev.map((c) =>
          c.id === activeConversation.id
            ? { ...c, sessionId: newSessionId, updatedAt: new Date().toISOString() }
            : c
        )
      );
      setResettingSession(false);
    }
  }, [activeConversation, settings, showNotice]);

  const updateAssistantMessage = useCallback((convId, msgId, updater) => {
    setConversations((prev) =>
      prev.map((c) => {
        if (c.id !== convId) return c;
        return {
          ...c,
          updatedAt: new Date().toISOString(),
          messages: c.messages.map((m) =>
            m.id === msgId ? (typeof updater === 'function' ? updater(m) : { ...m, ...updater }) : m
          ),
        };
      })
    );
  }, []);

  const handleStop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const submitPrompt = useCallback(
    async (overrideText) => {
      const text = (overrideText ?? inputText).trim();
      const image = overrideText !== undefined ? null : attachedImage;

      if ((!text && !image) || abortRef.current || !activeConversation) return;

      const convId = activeConversation.id;
      const sessionId = activeConversation.sessionId;
      const priorMessages = activeConversation.messages;
      const now = new Date().toISOString();

      const userMessage = {
        id: createSessionId(),
        role: 'user',
        content: text,
        image: image || null,
        createdAt: now,
      };

      const assistantMsgId = createSessionId();
      const placeholderAssistant = {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        isPending: true,
        isError: false,
        status: null,
        chunks: [],
        citations: [],
        figures: [],
        answerImages: [],
        traceId: null,
        rawMeta: { source: settings.mode, model: settings.gemmaModel },
        createdAt: now,
      };

      setConversations((prev) =>
        prev.map((c) => {
          if (c.id !== convId) return c;
          const isFirst = c.messages.length === 0;
          return {
            ...c,
            title: isFirst ? deriveTitle(text, image) : c.title,
            updatedAt: now,
            messages: [...c.messages, userMessage, placeholderAssistant],
          };
        })
      );

      if (overrideText === undefined) {
        setInputText('');
        setAttachedImage(null);
      }

      const controller = new AbortController();
      abortRef.current = controller;
      setIsGenerating(true);

      try {
        const result =
          settings.mode === 'gemma'
            ? await queryGemmaDirect({
                history: priorMessages,
                query: text,
                image,
                settings,
                signal: controller.signal,
                onDelta: (partial) => {
                  updateAssistantMessage(convId, assistantMsgId, {
                    content: partial,
                    isPending: true,
                  });
                },
              })
            : await queryRagApi({
                query: text,
                image,
                sessionId,
                settings,
                signal: controller.signal,
              });

        updateAssistantMessage(convId, assistantMsgId, {
          ...result,
          isPending: false,
          isError: false,
        });
      } catch (err) {
        if (controller.signal.aborted) {
          updateAssistantMessage(convId, assistantMsgId, (m) => ({
            ...m,
            content: m.content
              ? `${m.content}\n\n*(Generation stopped)*`
              : 'Generation stopped.',
            isPending: false,
            isError: false,
            status: 'cancelled',
          }));
        } else {
          updateAssistantMessage(convId, assistantMsgId, {
            content: err.message || 'An unexpected error occurred.',
            commandHint: err.commandHint || null,
            isPending: false,
            isError: true,
          });
        }
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
          setIsGenerating(false);
        }
      }
    },
    [
      inputText,
      attachedImage,
      activeConversation,
      settings,
      updateAssistantMessage,
    ]
  );

  const visibleHistory = useMemo(
    () => conversations.filter((c) => c.messages.length > 0),
    [conversations]
  );

  return (
    <div className="app-shell">
      <Sidebar
        open={sidebarOpen}
        activeTab={sidebarTab}
        onTabChange={setSidebarTab}
        onCloseMobile={() => setSidebarOpen(false)}
        conversations={visibleHistory}
        activeConversationId={activeConversation?.id}
        activeSessionId={activeConversation?.sessionId}
        onSelectConversation={handleSelectConversation}
        onNewChat={handleNewChat}
        onDeleteConversation={handleDeleteConversation}
        onClearHistory={handleClearHistory}
        settings={settings}
        onUpdateSettings={handleUpdateSettings}
        onResetSettings={handleResetSettings}
        onResetSession={handleResetSession}
        resettingSession={resettingSession}
      />

      <main className="main-area">
        <ChatHeader
          title={activeConversation?.title}
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen((v) => !v)}
          mode={settings.mode}
          gemmaModel={settings.gemmaModel}
          theme={theme}
          onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
          hasMessages={(activeConversation?.messages?.length || 0) > 0}
          resettingSession={resettingSession}
          onResetSession={handleResetSession}
          onNewChat={handleNewChat}
        />

        {notice && (
          <div
            style={{
              maxWidth: 'var(--content-max-width)',
              width: 'calc(100% - 48px)',
              margin: '10px auto 0',
            }}
          >
            <div className={`status-banner ${notice.type}`} style={{ marginTop: 0 }}>
              {notice.text}
            </div>
          </div>
        )}

        <MessageList
          messages={activeConversation?.messages || []}
          settings={settings}
          onZoomImage={setZoomImage}
        >
          <WelcomeState
            mode={settings.mode}
            onPickPrompt={(promptText) => submitPrompt(promptText)}
          />
        </MessageList>

        <MessageInput
          value={inputText}
          onChange={setInputText}
          attachedImage={attachedImage}
          onAttachImage={setAttachedImage}
          onRemoveImage={() => setAttachedImage(null)}
          onSend={() => submitPrompt()}
          onStop={handleStop}
          isGenerating={isGenerating}
          onZoomImage={setZoomImage}
        />
      </main>

      <ImageModal image={zoomImage} onClose={() => setZoomImage(null)} />
    </div>
  );
}
