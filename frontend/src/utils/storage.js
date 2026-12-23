const CONVERSATIONS_KEY = 'rag_chat_conversations_v1';
const SETTINGS_KEY = 'rag_chat_settings_v1';
const THEME_KEY = 'rag_chat_theme_v1';

export const DEFAULT_SETTINGS = {
  mode: 'rag', // 'rag' | 'gemma'
  // RAG HTTP API (python -m backend.api.run_server --serve --port 8000)
  ragBaseUrl: import.meta.env.VITE_RAG_API_URL || 'http://127.0.0.1:8000',
  apiKey: '',
  generateAnswer: true,
  useDevProxy: Boolean(import.meta.env.DEV),
  // Direct Local Gemma 128K OpenAI-compatible server
  gemmaBaseUrl: import.meta.env.VITE_GEMMA_BASE_URL || 'http://127.0.0.1:1235/v1',
  gemmaModel: import.meta.env.VITE_GEMMA_MODEL || 'google/gemma-4-e4b',
  maxTokens: 1024,
  timeoutSeconds: 1800,
  streamGemma: false,
  systemPrompt:
    'You are a careful, factual assistant. Answer clearly and concisely using the provided context or question.',
  // Phoenix tracing UI
  phoenixUrl: import.meta.env.VITE_PHOENIX_URL || 'http://127.0.0.1:6006',
  phoenixProject: import.meta.env.VITE_PHOENIX_PROJECT || 'Rag_eval',
};

export function createSessionId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `sess_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

export function createNewConversation(title = 'New chat') {
  const now = new Date().toISOString();
  return {
    id: createSessionId(),
    sessionId: createSessionId(),
    title,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

export function loadSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw);
    return { ...DEFAULT_SETTINGS, ...parsed };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings) {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // Ignore quota errors
  }
}

export function loadConversations() {
  try {
    const raw = localStorage.getItem(CONVERSATIONS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveConversations(conversations) {
  try {
    // Strip heavy image data URLs only if quota is hit
    localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(conversations));
  } catch {
    try {
      const trimmed = conversations.map((conv) => ({
        ...conv,
        messages: conv.messages.map((m) =>
          m.image
            ? {
                ...m,
                image: {
                  name: m.image.name,
                  formatLabel: m.image.formatLabel,
                  width: m.image.width,
                  height: m.image.height,
                  size: m.image.size,
                },
              }
            : m
        ),
      }));
      localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(trimmed));
    } catch {
      // Ignore if still full
    }
  }
}

export function loadTheme() {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // Ignore
  }
  return 'light';
}

export function saveTheme(theme) {
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    // Ignore
  }
}

export function formatTime(isoString) {
  try {
    return new Date(isoString).toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return '';
  }
}

export function groupConversationsByDate(conversations) {
  const startOfToday = new Date();
  startOfToday.setHours(0, 0, 0, 0);
  const startOfYesterday = new Date(startOfToday);
  startOfYesterday.setDate(startOfYesterday.getDate() - 1);

  const today = [];
  const yesterday = [];
  const earlier = [];

  for (const conv of conversations) {
    const d = new Date(conv.updatedAt || conv.createdAt);
    if (d >= startOfToday) {
      today.push(conv);
    } else if (d >= startOfYesterday) {
      yesterday.push(conv);
    } else {
      earlier.push(conv);
    }
  }

  return [
    { label: 'Today', items: today },
    { label: 'Yesterday', items: yesterday },
    { label: 'Previous', items: earlier },
  ].filter((g) => g.items.length > 0);
}
