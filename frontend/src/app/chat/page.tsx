'use client';

import React, { useState, useEffect, useRef } from 'react';
import { useRouter } from 'next/navigation';
import Link from 'next/link';
import { 
  MessageSquare, Plus, Search, LogOut, Trash2, Edit3, 
  User, Cpu, Send, Volume2, Paperclip, Image as ImageIcon, Trash, 
  Moon, Sun, Check, Copy, ThumbsUp, ThumbsDown, Menu, X, Pin
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { useAuthStore, useChatStore, useThemeStore } from '../../store';
import MarkdownMessage from '../../components/MarkdownMessage';

const getUserName = (email: string) => {
  let username = email.split('@')[0];
  // Remove trailing numbers (e.g. kishormaity2004 -> kishormaity)
  username = username.replace(/\d+$/, '');
  
  // Format kishormaity to Kishor Maity
  if (username.toLowerCase() === 'kishormaity') {
    return 'Kishor Maity';
  }
  
  const parts = username.split(/[\._\-]+/);
  return parts.map(part => part.charAt(0).toUpperCase() + part.slice(1)).join(' ');
};

const getUserInitials = (name: string) => {
  const parts = name.trim().split(/\s+/);
  if (parts.length >= 2) {
    return (parts[0].charAt(0) + parts[1].charAt(0)).toUpperCase();
  }
  return name.substring(0, 2).toUpperCase();
};

export default function ChatPage() {
  const router = useRouter();
  
  // Stores
  const { isAuthenticated, user, logout } = useAuthStore();
  const { 
    conversations, currentConversation, activeConversationId, isStreaming, isLoading, error, config,
    loadConversations, loadConversation, selectConversation, createConversation, 
    deleteConversation, renameConversation, sendMessage, stopStreaming, updateConfig, clearCurrentConversation
  } = useChatStore();
  const { theme, initTheme } = useThemeStore();

  // Local state
  const [isClient, setIsClient] = useState(false);
  const [inputMessage, setInputMessage] = useState('');
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [searchQuery, setSearchQuery] = useState('');
  const [copiedMessageIdx, setCopiedMessageIdx] = useState<number | null>(null);
  const [likedMessages, setLikedMessages] = useState<Record<number, 'like' | 'dislike'>>({});
  
  // Rename state
  const [editingConvId, setEditingConvId] = useState<string | null>(null);
  const [editTitleText, setEditTitleText] = useState('');

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Guard routes & hydration checks
  useEffect(() => {
    setIsClient(true);
    initTheme();
  }, [initTheme]);

  useEffect(() => {
    if (isClient && !isAuthenticated) {
      router.push('/login');
    }
  }, [isClient, isAuthenticated, router]);

  // Load conversations once logged in
  useEffect(() => {
    if (isAuthenticated && user?.email) {
      loadConversations(user.email);
    }
  }, [isAuthenticated, user?.email, loadConversations]);

  // Scroll to bottom on stream/message update (instant during streaming to avoid layout jitter)
  useEffect(() => {
    const el = messagesEndRef.current;
    if (!el) return;
    const container = el.parentElement?.parentElement;
    if (container) {
      const distanceFromBottom = container.scrollHeight - container.scrollTop - container.clientHeight;
      if (distanceFromBottom > 160 && isStreaming) {
        return;
      }
    }
    el.scrollIntoView({ behavior: isStreaming ? 'auto' : 'smooth' });
  }, [currentConversation?.messages, isStreaming]);

  // Auto-grow textarea height
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 200)}px`;
    }
  }, [inputMessage]);

  if (!isClient || !isAuthenticated || !user) {
    return (
      <div className="min-h-screen bg-neutral-950 flex items-center justify-center">
        <div className="w-12 h-12 border-4 border-indigo-500 border-t-transparent rounded-full animate-spin" />
      </div>
    );
  }

  const handleSendMessage = async () => {
    if (!inputMessage.trim() || isStreaming) return;
    const query = inputMessage;
    setInputMessage('');
    await sendMessage(user.email, query);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const handleCopy = (text: string, index: number) => {
    navigator.clipboard.writeText(text);
    setCopiedMessageIdx(index);
    setTimeout(() => setCopiedMessageIdx(null), 2000);
  };

  const startEditing = (id: string, currentTitle: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setEditingConvId(id);
    setEditTitleText(currentTitle);
  };

  const saveRename = async (id: string) => {
    if (editTitleText.trim() && editTitleText.trim() !== 'New Chat') {
      await renameConversation(user.email, id, editTitleText.trim());
    }
    setEditingConvId(null);
  };

  // Basic custom markdown and code block parser
  const renderMessageContent = (content: string) => {
    if (!content) return <span className="animate-pulse">Thinking...</span>;

    const parts = content.split(/(```[\s\S]*?```)/g);
    return parts.map((part, index) => {
      // Code Block
      if (part.startsWith('```')) {
        const lines = part.split('\n');
        const language = lines[0].replace('```', '').trim() || 'code';
        const codeText = lines.slice(1, -1).join('\n');

        return (
          <div key={index} className="my-3 border border-neutral-800 rounded-xl overflow-hidden bg-neutral-950 font-mono text-xs max-w-full">
            <div className="flex justify-between items-center px-4 py-2 border-b border-neutral-800 bg-neutral-900/60 text-neutral-400">
              <span className="uppercase text-[10px] tracking-wider font-bold">{language}</span>
              <button 
                onClick={() => handleCopy(codeText, index)}
                className="flex items-center gap-1 hover:text-neutral-200 transition-colors cursor-pointer"
              >
                {copiedMessageIdx === index ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-400" /> Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" /> Copy
                  </>
                )}
              </button>
            </div>
            <pre className="p-4 overflow-x-auto text-neutral-300">
              <code>{codeText}</code>
            </pre>
          </div>
        );
      }

      // Format simple bold text and lists inline
      const textLines = part.split('\n');
      return (
        <div key={index} className="flex flex-col gap-1.5 leading-relaxed">
          {textLines.map((line, lIdx) => {
            // Unordered lists
            if (line.trim().startsWith('* ') || line.trim().startsWith('- ')) {
              return (
                <ul key={lIdx} className="list-disc pl-6 py-0.5 text-neutral-300">
                  <li>{line.trim().substring(2)}</li>
                </ul>
              );
            }
            // Numbered lists
            const numMatch = line.trim().match(/^(\d+)\.\s(.*)/);
            if (numMatch) {
              return (
                <ol key={lIdx} className="list-decimal pl-6 py-0.5 text-neutral-300">
                  <li value={parseInt(numMatch[1])}>{numMatch[2]}</li>
                </ol>
              );
            }
            // Paragraph lines
            return (
              <p key={lIdx} className="text-neutral-300">
                {line.split(/(\*\*.*?\*\*)/g).map((chunk, cIdx) => {
                  if (chunk.startsWith('**') && chunk.endsWith('**')) {
                    return <strong key={cIdx} className="text-white font-bold">{chunk.slice(2, -2)}</strong>;
                  }
                  return chunk;
                })}
              </p>
            );
          })}
        </div>
      );
    });
  };

  const filteredConversations = conversations.filter(c => 
    c.title.toLowerCase().includes(searchQuery.toLowerCase())
  );

  return (
    <div className={`h-screen flex overflow-hidden ${theme === 'dark' ? 'dark bg-neutral-950 text-neutral-50' : 'bg-neutral-50 text-neutral-900'}`}>
      
      {/* Sidebar Backdrop overlay on mobile */}
      {isSidebarOpen && (
        <div 
          className="fixed inset-0 bg-black/60 z-30 md:hidden backdrop-blur-sm transition-opacity duration-300"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      {/* Sidebar collapsible drawer */}
      <aside 
        className={`
          fixed inset-y-0 left-0 w-64 z-40 bg-neutral-950/95 md:bg-neutral-900/40 border-r border-neutral-800 md:border-neutral-200/5 md:dark:border-neutral-900 
          transform transition-transform duration-300 ease-in-out backdrop-blur-xl h-full flex flex-col justify-between 
          ${isSidebarOpen ? 'translate-x-0' : '-translate-x-full md:translate-x-0'}
          md:relative md:w-64 md:translate-x-0
        `}
      >
        <div className="flex flex-col flex-1 p-4 overflow-hidden">
          {/* Logo & Close sidebar */}
          <div className="flex items-center justify-between mb-4">
            <Link href="/" className="flex items-center">
              <span className="font-bold tracking-tight text-neutral-200">IntelliDocs</span>
            </Link>
            <button 
              onClick={() => setIsSidebarOpen(false)} 
              className="p-1.5 rounded-lg hover:bg-neutral-800/40 text-neutral-400 hover:text-neutral-200 transition-colors md:hidden"
            >
              <X className="w-5 h-5" />
            </button>
          </div>

          {/* New Chat Button */}
          <button 
            onClick={() => {
              createConversation();
              if (window.innerWidth < 768) setIsSidebarOpen(false);
            }}
            className="w-full bg-indigo-600 hover:bg-indigo-700 text-white rounded-xl py-3 px-4 flex items-center justify-center gap-2 font-medium text-sm shadow-lg shadow-indigo-600/10 cursor-pointer hover:scale-[1.01] transition-all mb-4"
          >
            <Plus className="w-4 h-4" /> New Conversation
          </button>

          {/* Search conversations */}
          <div className="relative mb-4">
            <span className="absolute inset-y-0 left-0 pl-3 flex items-center text-neutral-500">
              <Search className="w-4 h-4" />
            </span>
            <input 
              type="text" 
              placeholder="Search chat history..." 
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full bg-neutral-950/40 border border-neutral-800/60 rounded-xl py-2.5 pl-9 pr-4 text-xs focus:outline-none focus:border-indigo-500 transition-colors placeholder-neutral-600"
            />
          </div>

          {/* Conversations List */}
          <div className="flex-1 overflow-y-auto flex flex-col gap-1.5 pr-1">
            <div className="text-[10px] font-bold text-neutral-500 uppercase tracking-widest px-2 mb-1.5">Conversations</div>
            
            {isLoading && conversations.length === 0 ? (
              <div className="flex flex-col gap-2 p-2">
                <div className="h-10 rounded-xl shimmer" />
                <div className="h-10 rounded-xl shimmer" />
                <div className="h-10 rounded-xl shimmer" />
              </div>
            ) : filteredConversations.length === 0 ? (
              <div className="text-center py-8 text-xs text-neutral-500">No conversations found</div>
            ) : (
              filteredConversations.map((conv) => {
                const isActive = activeConversationId === conv.id;
                const isEditing = editingConvId === conv.id;

                return (
                  <div 
                    key={conv.id}
                    onClick={() => {
                      if (!isEditing) {
                        loadConversation(user.email, conv.id);
                        if (window.innerWidth < 768) setIsSidebarOpen(false);
                      }
                    }}
                    className={`group w-full rounded-xl py-3 px-3 flex items-center justify-between text-left transition-all border cursor-pointer ${
                      isActive 
                        ? 'bg-indigo-600/10 border-indigo-500/20 text-white' 
                        : 'border-transparent hover:bg-neutral-800/30 text-neutral-400 hover:text-neutral-200'
                    }`}
                  >
                    <div className="flex items-center gap-3 flex-1 min-w-0">
                      <MessageSquare className={`w-4 h-4 flex-shrink-0 ${isActive ? 'text-indigo-400' : 'text-neutral-500'}`} />
                      {isEditing ? (
                        <input 
                          type="text" 
                          value={editTitleText}
                          onChange={(e) => setEditTitleText(e.target.value)}
                          onBlur={() => saveRename(conv.id)}
                          onKeyDown={(e) => e.key === 'Enter' && saveRename(conv.id)}
                          onClick={(e) => e.stopPropagation()}
                          className="w-full bg-neutral-950 border border-neutral-800 rounded px-1.5 py-0.5 text-xs text-white focus:outline-none"
                          autoFocus
                        />
                      ) : (
                        <span className="text-xs truncate font-medium">{conv.title}</span>
                      )}
                    </div>

                    {!isEditing && (
                      <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                        <button 
                          onClick={(e) => startEditing(conv.id, conv.title, e)}
                          className="p-1 rounded text-neutral-500 hover:text-neutral-200 hover:bg-neutral-800"
                        >
                          <Edit3 className="w-3 h-3" />
                        </button>
                        <button 
                          onClick={(e) => { e.stopPropagation(); deleteConversation(user.email, conv.id); }}
                          className="p-1 rounded text-neutral-500 hover:text-red-400 hover:bg-red-500/10"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* User Info & Settings */}
        <div className="p-4 border-t border-neutral-200/5 dark:border-neutral-900 bg-neutral-950/20">
          <div className="flex items-center justify-between gap-3 mb-4">
            <div className="flex items-center gap-3 min-w-0">
              <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-indigo-500 to-cyan-400 flex items-center justify-center font-bold text-white text-xs flex-shrink-0 shadow-inner overflow-hidden">
                {user.picture ? (
                  <img 
                    src={user.picture} 
                    alt={user.name || user.email} 
                    className="w-full h-full object-cover" 
                    referrerPolicy="no-referrer" 
                  />
                ) : (
                  getUserInitials(user.name || getUserName(user.email))
                )}
              </div>
              <div className="flex flex-col min-w-0">
                <span className="text-xs font-bold truncate text-neutral-200">
                  {user.email.startsWith('demo_') ? 'Demo workspace' : (user.name || getUserName(user.email))}
                </span>
                <span className="text-[10px] text-neutral-500 truncate">
                  {user.email.startsWith('demo_') ? 'Sample documents' : user.email}
                </span>
              </div>
            </div>
          </div>
          <button 
            onClick={logout}
            className="w-full bg-neutral-850 hover:bg-red-500/10 border border-neutral-800 hover:border-red-500/20 text-neutral-400 hover:text-red-400 rounded-xl py-2.5 flex items-center justify-center gap-2 text-xs font-semibold transition-all cursor-pointer"
          >
            <LogOut className="w-3.5 h-3.5" /> Log Out
          </button>
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="flex-1 flex flex-col justify-between overflow-hidden relative">
        
        {/* Chat Header */}
        <header className="h-16 border-b border-neutral-200/5 dark:border-neutral-900 px-4 md:px-6 flex items-center justify-between bg-neutral-900/20 backdrop-blur-xl z-20">
          <div className="flex items-center gap-3">
            <button 
              onClick={() => setIsSidebarOpen(true)} 
              className="p-2 rounded-lg hover:bg-neutral-800/40 text-neutral-400 hover:text-neutral-200 transition-colors md:hidden"
            >
              <Menu className="w-5 h-5" />
            </button>
            <h2 className="font-bold text-sm md:text-base max-w-[200px] md:max-w-md truncate">
              {currentConversation?.title || 'New Conversation'}
            </h2>
          </div>

          <div className="flex items-center gap-3" />
        </header>

        {/* Chat History Panel */}
        <div className="flex-1 overflow-y-auto px-4 py-6 md:px-6 flex flex-col gap-6 scroll-smooth z-10">
          {!currentConversation || currentConversation.messages.length === 0 ? (
            /* Empty state */
            <div className="flex-1 flex flex-col items-center justify-center text-center p-8 max-w-lg mx-auto">
              <div className="w-16 h-16 rounded-2xl bg-gradient-to-tr from-indigo-500 to-cyan-400 flex items-center justify-center shadow-xl shadow-indigo-500/10 mb-6">
                <MessageSquare className="w-8 h-8 text-white" />
              </div>
              <h3 className="text-xl font-bold mb-2">IntelliDocs</h3>
              <p className="text-neutral-400 text-sm leading-relaxed mb-6">
                Ask questions about your documents and get grounded answers with citations.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full">
                <button onClick={() => setInputMessage('Compare Project Alpha and Project Beta')} className="p-3 border border-neutral-800 rounded-xl bg-neutral-900/20 hover:bg-neutral-900/50 text-left text-xs text-neutral-300 transition-colors">
                  Compare Project Alpha and Project Beta
                </button>
                <button onClick={() => setInputMessage('Find the document named hybrid_retrieval_design.md')} className="p-3 border border-neutral-800 rounded-xl bg-neutral-900/20 hover:bg-neutral-900/50 text-left text-xs text-neutral-300 transition-colors">
                  Find the document named hybrid_retrieval_design.md
                </button>
                <button onClick={() => setInputMessage('How does cross-encoder reranking work?')} className="p-3 border border-neutral-800 rounded-xl bg-neutral-900/20 hover:bg-neutral-900/50 text-left text-xs text-neutral-300 transition-colors">
                  How does cross-encoder reranking work?
                </button>
                <button onClick={() => setInputMessage('Find documents in the security folder modified in November 2026')} className="p-3 border border-neutral-800 rounded-xl bg-neutral-900/20 hover:bg-neutral-900/50 text-left text-xs text-neutral-300 transition-colors">
                  Find documents in the security folder modified in November 2026
                </button>
              </div>
            </div>
          ) : (
            /* Chat Messages */
            currentConversation.messages.map((msg, index) => {
              const isUser = msg.role === 'user';
              return (
                <motion.div
                  key={index}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className={`flex gap-3 max-w-5xl w-full mx-auto ${isUser ? 'justify-end' : 'justify-start'}`}
                >
                  {/* Avatar */}
                  {!isUser && (
                    <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-indigo-500 to-cyan-400 flex items-center justify-center font-bold text-white text-xs flex-shrink-0 shadow shadow-indigo-500/20">
                      G
                    </div>
                  )}

                  {/* Bubble body */}
                  <div className={`flex flex-col gap-1.5 ${isUser ? 'max-w-[75%]' : 'flex-1 min-w-0'}`}>
                    <div className={`text-sm ${
                      isUser 
                        ? 'px-4 py-2.5 rounded-2xl bg-indigo-600 border border-indigo-500 text-white rounded-tr-none shadow-sm' 
                        : 'py-0.5'
                    }`}>
                      {isUser ? (
                        <p className="leading-relaxed whitespace-pre-wrap">{msg.content}</p>
                      ) : (
                        <MarkdownMessage
                          content={msg.content}
                          sources={msg.sources}
                          trace={msg.trace}
                          isStreaming={isStreaming && index === currentConversation.messages.length - 1}
                        />
                      )}
                    </div>

                    {/* Feedbacks and actions */}
                    {!isUser && msg.content && (
                      <div className="flex items-center justify-between text-[10px] text-neutral-500 px-1 mt-0.5">
                        <span className="flex items-center gap-1">
                          <Cpu className="w-3 h-3 text-cyan-400" /> Response generated using context.
                        </span>
                        <div className="flex items-center gap-2">
                          <button 
                            onClick={() => handleCopy(msg.content, index)}
                            className="hover:text-neutral-300 transition-colors flex items-center gap-0.5 cursor-pointer"
                          >
                            {copiedMessageIdx === index ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                            {copiedMessageIdx === index ? 'Copied' : 'Copy'}
                          </button>
                          <button 
                            onClick={() => setLikedMessages({ ...likedMessages, [index]: 'like' })}
                            className={`hover:text-neutral-300 transition-colors ${likedMessages[index] === 'like' ? 'text-indigo-400' : ''}`}
                          >
                            <ThumbsUp className="w-3 h-3" />
                          </button>
                          <button 
                            onClick={() => setLikedMessages({ ...likedMessages, [index]: 'dislike' })}
                            className={`hover:text-neutral-300 transition-colors ${likedMessages[index] === 'dislike' ? 'text-red-400' : ''}`}
                          >
                            <ThumbsDown className="w-3 h-3" />
                          </button>
                        </div>
                      </div>
                    )}
                  </div>

                  {isUser && (
                    <div className="w-8 h-8 rounded-full bg-neutral-800 flex items-center justify-center font-bold text-neutral-300 text-xs flex-shrink-0">
                      U
                    </div>
                  )}
                </motion.div>
              );
            })
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Input Text Box Bar */}
        <div className="px-4 py-3 md:px-6 border-t border-neutral-200/5 dark:border-neutral-900 bg-neutral-950/20 z-20">
          <div className="max-w-5xl mx-auto flex flex-col gap-1.5">
            <div className="relative border border-neutral-800 rounded-2xl bg-neutral-900/60 flex items-end gap-2 p-2">
              <textarea 
                ref={textareaRef}
                rows={1}
                value={inputMessage}
                onChange={(e) => setInputMessage(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask anything about your documents..."
                className="w-full bg-transparent resize-none border-0 text-sm focus:ring-0 focus:outline-none px-3 py-2 max-h-40 min-h-[40px] text-neutral-200 placeholder-neutral-500"
                disabled={isStreaming}
              />
              {isStreaming ? (
                <button
                  type="button"
                  onClick={stopStreaming}
                  className="px-3 py-2 bg-neutral-800 hover:bg-neutral-700 text-neutral-200 rounded-xl text-xs font-medium transition-colors shrink-0 cursor-pointer"
                >
                  Stop Generating
                </button>
              ) : (
                <button 
                  type="button"
                  onClick={handleSendMessage}
                  disabled={!inputMessage.trim()}
                  aria-label="Send message"
                  className="p-2 bg-indigo-600 disabled:bg-indigo-900/30 text-white rounded-xl hover:bg-indigo-700 disabled:text-neutral-600 transition-colors shrink-0 cursor-pointer flex items-center justify-center"
                >
                  <Send className="w-4 h-4" />
                </button>
              )}
            </div>
          </div>
        </div>
      </main>


    </div>
  );
}
