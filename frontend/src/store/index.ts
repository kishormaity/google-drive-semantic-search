import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { apiService } from '../services/api';
import { runBrowserChat } from '../services/browserChat';
import { runBrowserSync } from '../services/browserSync';
import { User, Conversation, ConversationSummary, ModelConfig, Message } from '../types';

// === 1. AUTHENTICATION STORE ===
interface AuthState {
  isAuthenticated: boolean;
  user: User | null;
  isLoading: boolean;
  error: string | null;
  login: (email: string) => Promise<boolean>;
  logout: () => void;
  clearError: () => void;
  cancelLogin: () => void;
}

export const useAuthStore = create<AuthState>()(
  persist(
    (set) => ({
      isAuthenticated: false,
      user: null,
      isLoading: false,
      error: null,
      login: async (email: string) => {
        if (useAuthStore.getState().isLoading) return false;
        set({ isLoading: true, error: null });
        let popup: Window | null = null;
        if (typeof window !== 'undefined') {
          const width = 500;
          const height = 650;
          const left = window.screen.width / 2 - width / 2;
          const top = window.screen.height / 2 - height / 2;
          popup = window.open('about:blank', 'Google OAuth', `width=${width},height=${height},left=${left},top=${top}`);
        }
        try {
          const targetEmail = email.trim() || `session-${Math.random().toString(36).substring(2, 9)}`;
          const res = await apiService.login(targetEmail);

          if (res.success) {
            try { popup?.close(); } catch {}
            if (res.session_token) {
              apiService.setSessionToken(res.session_token);
            }
            if (process.env.NEXT_PUBLIC_INFERENCE_MODE === 'browser' && res.requires_browser_sync) {
              await runBrowserSync(res.email);
            }
            set({ 
              isAuthenticated: true, 
              user: { 
                email: res.email, 
                name: res.name || undefined, 
                picture: res.picture || undefined 
              }, 
              isLoading: false 
            });
            return true;
          }
          
          if (res.requires_auth && res.auth_url) {
            if (!res.auth_url.startsWith('https://accounts.google.com/')) {
              try { popup?.close(); } catch {}
              set({ isLoading: false, error: 'Invalid OAuth authorization URL.' });
              return false;
            }
            if (!popup || popup.closed) {
              set({ isLoading: false, error: 'Popup blocked. Please allow popups for this site.' });
              return false;
            }
            popup.location.href = res.auth_url;
            
            return new Promise<boolean>((resolve) => {
              let pollInterval: any;
              let isResolved = false;
              let pollCount = 0;
              const maxPolls = 160; // 160 * 1.5s = 240s (4 minutes) max login timeout

              const handleSuccess = async (successRes: any) => {
                if (isResolved) return;
                isResolved = true;
                clearInterval(pollInterval);
                if (successRes.session_token) {
                  apiService.setSessionToken(successRes.session_token);
                }
                if (process.env.NEXT_PUBLIC_INFERENCE_MODE === 'browser' && successRes.requires_browser_sync) {
                  try {
                    await runBrowserSync(successRes.email);
                  } catch (syncErr: any) {
                    set({ isLoading: false, error: syncErr?.message || 'Document synchronization failed.' });
                    resolve(false);
                    return;
                  }
                }
                try {
                  popup?.close();
                } catch {}
                set({
                  isAuthenticated: true,
                  user: {
                    email: successRes.email,
                    name: successRes.name || undefined,
                    picture: successRes.picture || undefined
                  },
                  isLoading: false,
                  error: null
                });
                resolve(true);
              };
              
              pollInterval = setInterval(async () => {
                if (isResolved) return;
                
                // Check if user clicked cancel manually in the UI
                if (!useAuthStore.getState().isLoading) {
                  console.log("[useAuthStore.login] Polling stopped - login was cancelled.");
                  isResolved = true;
                  clearInterval(pollInterval);
                  try {
                    popup?.close();
                  } catch (e) {}
                  resolve(false);
                  return;
                }
                
                pollCount++;
                if (pollCount > maxPolls) {
                  console.log("[useAuthStore.login] Polling timeout reached. Rejecting auth.");
                  isResolved = true;
                  clearInterval(pollInterval);
                  try {
                    popup?.close();
                  } catch (e) {}
                  set({ isLoading: false, error: 'Sign-in timed out. Please try again.' });
                  resolve(false);
                  return;
                }
                
                try {
                  if (res.tx_id) {
                    const statusRes = await apiService.getAuthStatus(targetEmail, res.tx_id);
                    if (statusRes.status === 'authenticated') {
                      clearInterval(pollInterval);
                      const finalRes = await apiService.login(statusRes.email || targetEmail, res.tx_id);
                      if (finalRes.success && finalRes.session_token) {
                        handleSuccess(finalRes);
                      } else {
                        isResolved = true;
                        set({ isLoading: false, error: 'Failed to finalize authenticated workspace.' });
                        resolve(false);
                      }
                    } else if (statusRes.status === 'failed' || statusRes.status === 'expired' || statusRes.status === 'cancelled') {
                      isResolved = true;
                      clearInterval(pollInterval);
                      try {
                        popup?.close();
                      } catch (e) {}
                      set({ isLoading: false, error: statusRes.error || `Authentication ${statusRes.status}.` });
                      resolve(false);
                    }
                  } else {
                    const checkRes = await apiService.login(targetEmail);
                    if (checkRes.success || checkRes.status === 'indexing') {
                      handleSuccess(checkRes);
                    }
                  }
                } catch (err: any) {
                  console.log("[useAuthStore.login] [PollInterval] Error during polling status check:", err?.message || err);
                }
              }, 1500);
            });
          }
          
          console.log("[useAuthStore.login] Auth failed: requires_auth or auth_url is missing.");
          set({ isLoading: false });
          return false;
        } catch (e: any) {
          console.error("[useAuthStore.login] Login caught exception:", e);
          set({ error: e.message || 'Login failed', isLoading: false });
          return false;
        }
      },
      logout: () => {
        set({ isAuthenticated: false, user: null, error: null });
      },
      clearError: () => set({ error: null }),
      cancelLogin: () => {
        console.log("[useAuthStore.cancelLogin] Cancel login triggered.");
        set({ isLoading: false, error: 'Sign-in cancelled' });
      },
    }),
    {
      name: 'drive-search-auth',
      partialize: (state) => ({
        isAuthenticated: state.isAuthenticated,
        user: state.user,
      }),
      onRehydrateStorage: () => (state) => {
        if (state) {
          state.isLoading = false;
          state.error = null;
        }
      },
    }
  )
);

// === 2. CHAT & CONVERSATION STORE ===
interface ChatState {
  conversations: ConversationSummary[];
  currentConversation: Conversation | null;
  activeConversationId: string | null;
  isStreaming: boolean;
  abortController: AbortController | null;
  stopStreaming: () => void;
  isLoading: boolean;
  error: string | null;
  config: ModelConfig;
  loadConversations: (email: string) => Promise<void>;
  loadConversation: (email: string, id: string) => Promise<void>;
  selectConversation: (id: string | null) => void;
  createConversation: () => string; // returns new ID
  deleteConversation: (email: string, id: string) => Promise<void>;
  renameConversation: (email: string, id: string, title: string) => Promise<void>;
  sendMessage: (email: string, query: string) => Promise<void>;
  updateConfig: (config: Partial<ModelConfig>) => void;
  clearCurrentConversation: () => void;
}

const DEFAULT_CONFIG: ModelConfig = {
  model: 'openai/gpt-oss-20b',
  temperature: 0.01,
  retrieval_count: 8,
  evaluation_enabled: true,
  search_strategy: 'mmr',
  retrieval_mode: 'adaptive',
  confidence_threshold: 0.5,
  prompt_template: 'default',
  max_context_length: 6000,
};

export const useChatStore = create<ChatState>((set, get) => ({
  conversations: [],
  currentConversation: null,
  activeConversationId: null,
  isStreaming: false,
  abortController: null,
  stopStreaming: () => {
    const ctrl = get().abortController;
    if (ctrl) ctrl.abort();
    set({ isStreaming: false, abortController: null });
  },
  isLoading: false,
  error: null,
  config: { ...DEFAULT_CONFIG },

  loadConversations: async (email: string) => {
    set({ isLoading: true, error: null });
    try {
      const list = await apiService.listConversations(email);
      set({ conversations: list, isLoading: false });
    } catch (e: any) {
      set({ error: e.message || 'Failed to load chat history', isLoading: false });
    }
  },

  loadConversation: async (email: string, id: string) => {
    set({ isLoading: true, error: null });
    try {
      const details = await apiService.getConversation(email, id);
      set({ 
        currentConversation: details, 
        activeConversationId: id,
        isLoading: false 
      });
    } catch (e: any) {
      set({ error: e.message || 'Failed to load conversation details', isLoading: false });
    }
  },

  selectConversation: (id: string | null) => {
    if (!id) {
      set({ activeConversationId: null, currentConversation: null });
    } else {
      set({ activeConversationId: id });
    }
  },

  createConversation: () => {
    const newId = uuidv4();
    set({
      activeConversationId: newId,
      currentConversation: {
        id: newId,
        title: 'New Chat',
        messages: [],
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString()
      }
    });
    return newId;
  },

  deleteConversation: async (email: string, id: string) => {
    set({ error: null });
    try {
      await apiService.deleteConversation(email, id);
      const updatedList = get().conversations.filter(c => c.id !== id);
      set({ conversations: updatedList });
      
      // If we deleted the active conversation, clear active state
      if (get().activeConversationId === id) {
        set({ activeConversationId: null, currentConversation: null });
      }
    } catch (e: any) {
      set({ error: e.message || 'Failed to delete conversation' });
    }
  },

  renameConversation: async (email: string, id: string, title: string) => {
    set({ error: null });
    try {
      const updated = await apiService.renameConversation(email, id, title);
      
      // Update list
      const updatedList = get().conversations.map(c => 
        c.id === id ? { ...c, title: updated.title, updatedAt: updated.updatedAt } : c
      );
      set({ conversations: updatedList });
      
      // Update current active details
      if (get().activeConversationId === id && get().currentConversation) {
        set({ currentConversation: { ...get().currentConversation!, title: updated.title } });
      }
    } catch (e: any) {
      set({ error: e.message || 'Failed to rename conversation' });
    }
  },

  sendMessage: async (email: string, query: string) => {
    const activeId = get().activeConversationId || get().createConversation();
    
    // Add user message locally for immediate UI update
    const userMsg: Message = {
      role: 'user',
      content: query,
      timestamp: new Date().toISOString()
    };
    
    const existingMessages = get().currentConversation?.messages || [];
    const updatedMessages = [...existingMessages, userMsg];
    
    const existingTitle = get().currentConversation?.title;
    const resolvedTitle =
      existingTitle && existingTitle !== 'New Chat'
        ? existingTitle
        : query.substring(0, 40) + (query.length > 40 ? '...' : '');

    set({
      isStreaming: true,
      currentConversation: {
        id: activeId,
        title: resolvedTitle,
        messages: updatedMessages,
        createdAt: get().currentConversation?.createdAt || new Date().toISOString(),
        updatedAt: new Date().toISOString()
      }
    });

    // Add empty assistant response to stream into
    const assistantMsgPlaceholder: Message = {
      role: 'assistant',
      content: '',
      timestamp: new Date().toISOString()
    };
    set({
      currentConversation: {
        ...get().currentConversation!,
        messages: [...get().currentConversation!.messages, assistantMsgPlaceholder]
      }
    });

    const controller = new AbortController();
    set({ abortController: controller });
    let latestChunkText: string | null = null;
    let flushTimer: ReturnType<typeof setTimeout> | null = null;

    const flushChunk = () => {
      if (flushTimer) {
        clearTimeout(flushTimer);
        flushTimer = null;
      }
      if (latestChunkText === null) return;
      const textToCommit = latestChunkText;
      latestChunkText = null;
      const current = get().currentConversation;
      if (!current) return;
      const msgs = [...current.messages];
      const lastIdx = msgs.length - 1;
      if (lastIdx >= 0) {
        msgs[lastIdx] = { ...msgs[lastIdx], content: textToCommit };
        set({ currentConversation: { ...current, messages: msgs } });
      }
    };

    try {
      const useBrowserInference = process.env.NEXT_PUBLIC_INFERENCE_MODE === 'browser';
      if (useBrowserInference) {
        await runBrowserChat(
          email,
          query,
          activeId,
          (chunkText) => {
            latestChunkText = chunkText;
            if (!flushTimer) {
              flushTimer = setTimeout(flushChunk, 40);
            }
          },
          (err) => {
            set({ error: err });
          },
          (sources, trace) => {
            const current = get().currentConversation;
            if (!current) return;
            const msgs = [...current.messages];
            const lastIdx = msgs.length - 1;
            if (lastIdx >= 0 && msgs[lastIdx].role === 'assistant') {
              msgs[lastIdx] = { ...msgs[lastIdx], sources, trace };
              set({ currentConversation: { ...current, messages: msgs } });
            }
          },
          controller.signal
        );
      } else {
        await apiService.streamChat(
        email,
        query,
        activeId,
        get().config,
        // Chunk callback (batched ~40ms to prevent per-token layout thrash)
        (chunkText) => {
          latestChunkText = chunkText;
          if (!flushTimer) {
            flushTimer = setTimeout(flushChunk, 40);
          }
        },
        // Error callback
        (err) => {
          set({ error: err });
        },
        // Sources callback
        (sources, trace) => {
          const current = get().currentConversation;
          if (!current) return;
          const msgs = [...current.messages];
          const lastIdx = msgs.length - 1;
          if (lastIdx >= 0 && msgs[lastIdx].role === 'assistant') {
            msgs[lastIdx] = { ...msgs[lastIdx], sources, trace };
            set({ currentConversation: { ...current, messages: msgs } });
          }
        },
        undefined,
        controller.signal
      );
      }
      
      // Complete streaming, reload sidebar list to reflect new/updated conversation
      set({ isStreaming: false });
      flushChunk();
      await get().loadConversations(email);
    } catch (e: any) {
      flushChunk();
      const current = get().currentConversation;
      if (current) {
        const msgs = [...current.messages];
        const lastIdx = msgs.length - 1;
        if (lastIdx >= 0 && msgs[lastIdx].role === 'assistant' && !msgs[lastIdx].content.trim()) {
          msgs[lastIdx] = {
            ...msgs[lastIdx],
            content: e?.message || 'Unable to generate a response. Please try again.',
          };
          set({ currentConversation: { ...current, messages: msgs } });
        }
      }
      set({ error: e.message || 'Streaming failed', isStreaming: false, abortController: null });
    }
  },

  updateConfig: (newConfig: Partial<ModelConfig>) => {
    set(state => ({
      config: { ...state.config, ...newConfig }
    }));
  },

  clearCurrentConversation: () => {
    set({ activeConversationId: null, currentConversation: null });
  }
}));

// Helper function to generate UUID
function uuidv4() {
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
    const r = Math.random() * 16 | 0, v = c === 'x' ? r : (r & 0x3 | 0x8);
    return v.toString(16);
  });
}

// === 3. USER INTERFACE THEME STORE ===
interface ThemeState {
  theme: 'dark' | 'light';
  toggleTheme: () => void;
  initTheme: () => void;
}

export const useThemeStore = create<ThemeState>()(
  persist(
    (set, get) => ({
      theme: 'dark',
      toggleTheme: () => {
        // Mode toggle removed - force dark mode only
      },
      initTheme: () => {
        if (typeof window !== 'undefined') {
          const root = window.document.documentElement;
          root.classList.remove('light');
          root.classList.add('dark');
        }
      }
    }),
    {
      name: 'drive-search-theme',
    }
  )
);
