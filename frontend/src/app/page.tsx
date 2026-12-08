'use client';

import React, { useState, useEffect } from 'react';
import Link from 'next/link';
import { ArrowRight, Search, Database, Sparkles, Shield, Cpu, Check, FileText, Key, RefreshCw, MessageSquare } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { useThemeStore } from '../store';

export default function LandingPage() {
  const { theme, initTheme } = useThemeStore();
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false);

  useEffect(() => {
    initTheme();
  }, [initTheme]);

  const features = [
    {
      icon: <Search className="w-6 h-6 text-cyan-400" />,
      title: "Adaptive Hybrid Retrieval",
      description: "Combines dense FAISS retrieval, BM25 sparse search, Reciprocal Rank Fusion and cross-encoder reranking to retrieve relevant evidence."
    },
    {
      icon: <Database className="w-6 h-6 text-indigo-400" />,
      title: "User-Specific Drive Indexing",
      description: "Google OAuth authentication, isolated document indexes and user-specific metadata keep retrieval scoped to each workspace."
    },
    {
      icon: <Sparkles className="w-6 h-6 text-amber-400" />,
      title: "Grounded Conversational AI",
      description: "Context-aware conversations with source citations, progressive responses and abstention when supporting evidence is insufficient."
    },
    {
      icon: <Shield className="w-6 h-6 text-emerald-400" />,
      title: "Intelligent Document Discovery",
      description: "Find documents, count indexed files and filter collections through deterministic metadata operations without unnecessary LLM calls."
    }
  ];


  return (
    <div className={`min-h-screen ${theme === 'dark' ? 'dark bg-neutral-950 text-neutral-50' : 'bg-white text-neutral-900'}`}>
      
      {/* Full-Width Redesigned Navbar */}
      <header className="sticky top-0 w-full z-50 border-b border-neutral-200/10 dark:border-neutral-800/50 bg-white/80 dark:bg-neutral-950/80 backdrop-blur-md transition-all duration-300">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          <div className="flex items-center">
            <span className="font-bold tracking-tight text-lg dark:text-neutral-50">IntelliDocs</span>
          </div>

          <nav className="hidden md:flex items-center gap-8 text-sm font-medium">
            <Link href="#features" className="hover:text-cyan-400 transition-colors">Features</Link>
            <Link href="#architecture" className="hover:text-cyan-400 transition-colors">Architecture</Link>
            <Link href="#how-it-works" className="hover:text-cyan-400 transition-colors">How It Works</Link>
          </nav>

          <div className="hidden md:flex items-center gap-4">
            <Link href="/login" className="text-sm font-medium hover:text-cyan-400 transition-colors">
              Login
            </Link>
            <Link 
              href="/signup" 
              className="bg-indigo-600 hover:bg-indigo-700 text-white px-5 py-2.5 rounded-full text-sm font-medium shadow-lg shadow-indigo-600/30 transition-all hover:scale-105"
            >
              Get Started
            </Link>
          </div>

          {/* Mobile menu trigger */}
          <div className="flex md:hidden items-center gap-3">
            <button 
              onClick={() => setIsMobileMenuOpen(!isMobileMenuOpen)} 
              className="p-1 text-neutral-400 hover:text-neutral-50"
            >
              {isMobileMenuOpen ? '✕' : '☰'}
            </button>
          </div>
        </div>
      </header>

      {/* Mobile Drawer menu */}
      <AnimatePresence>
        {isMobileMenuOpen && (
          <motion.div 
            initial={{ opacity: 0, y: -20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            className="fixed top-20 left-1/2 -translate-x-1/2 w-[90%] z-40 bg-neutral-900 border border-neutral-800/80 rounded-2xl p-6 flex flex-col gap-4 shadow-2xl"
          >
            <Link href="#features" onClick={() => setIsMobileMenuOpen(false)} className="py-2 border-b border-neutral-800 font-medium">Features</Link>
            <Link href="#architecture" onClick={() => setIsMobileMenuOpen(false)} className="py-2 border-b border-neutral-800 font-medium">Architecture</Link>
            <Link href="#how-it-works" onClick={() => setIsMobileMenuOpen(false)} className="py-2 border-b border-neutral-800 font-medium">How It Works</Link>
            <div className="flex items-center justify-between mt-4">
              <Link href="/login" onClick={() => setIsMobileMenuOpen(false)} className="font-medium text-cyan-400">Login</Link>
              <Link 
                href="/signup" 
                onClick={() => setIsMobileMenuOpen(false)} 
                className="bg-indigo-600 text-white px-5 py-2.5 rounded-full font-medium"
              >
                Start Free
              </Link>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Hero Section */}
      <section className="relative pt-8 pb-10 md:pt-12 md:pb-14 flex flex-col items-center text-center overflow-hidden">
        {/* Glow Effects */}
        <div className="absolute top-1/4 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[500px] h-[500px] bg-indigo-500/10 rounded-full blur-[100px] pointer-events-none" />
        <div className="absolute top-1/3 left-1/3 w-[300px] h-[300px] bg-cyan-500/10 rounded-full blur-[80px] pointer-events-none" />

        <div className="w-[90%] max-w-4xl flex flex-col items-center">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6 }}
            className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-neutral-900/60 border border-indigo-500/20 text-xs font-semibold text-indigo-400 mb-6 backdrop-blur-md"
          >
            <Sparkles className="w-3.5 h-3.5" /> Google Drive + Adaptive RAG
          </motion.div>

          <motion.h1 
            initial={{ opacity: 0, y: 25 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.1 }}
            className="text-4xl md:text-7xl font-extrabold tracking-tight leading-[1.1] mb-6"
          >
            Your Personal AI Assistant <br/>
            <span className="gradient-text">for Google Drive</span>
          </motion.h1>

          <motion.p 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.2 }}
            className="text-neutral-400 text-lg md:text-xl max-w-2xl mb-10 leading-relaxed"
          >
            Connect, search and understand your documents with adaptive RAG, hybrid retrieval, context-aware conversations and source-backed answers.
          </motion.p>

          <motion.div 
            initial={{ opacity: 0, y: 15 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.3 }}
            className="flex flex-col sm:flex-row items-center gap-4 w-full justify-center"
          >
            <Link 
              href="/signup" 
              className="w-full sm:w-auto bg-gradient-to-r from-indigo-600 to-cyan-500 hover:from-indigo-700 hover:to-cyan-600 text-white px-8 py-4 rounded-full font-semibold shadow-xl shadow-indigo-500/20 flex items-center justify-center gap-2 group transition-all"
            >
              Get Started <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
            </Link>
            <Link 
              href="#features" 
              className="w-full sm:w-auto dark:bg-neutral-900 border dark:border-neutral-800 dark:hover:bg-neutral-800/50 px-8 py-4 rounded-full font-semibold transition-colors flex items-center justify-center"
            >
              Learn More
            </Link>
          </motion.div>
        </div>
      </section>

      {/* Feature Section */}
      <section id="features" className="py-24 border-t border-neutral-200/5 dark:border-neutral-900 bg-neutral-900/10 relative">
        <div className="w-[90%] max-w-6xl mx-auto">
          <div className="text-center mb-16">
            <h2 className="text-3xl md:text-5xl font-bold tracking-tight mb-4">Core AI Infrastructure</h2>
            <p className="text-neutral-400 max-w-xl mx-auto">Designed for relevant document retrieval, context-aware conversations and answers supported by evidence.</p>
          </div>

          <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6">
            {features.map((feat, i) => (
              <motion.div 
                key={i}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.5, delay: i * 0.1 }}
                className="p-6 rounded-2xl border border-neutral-200/5 dark:border-neutral-800/30 bg-neutral-900/40 hover:bg-neutral-900/70 transition-all group hover:-translate-y-1 duration-300 relative gradient-border"
              >
                <div className="w-12 h-12 rounded-xl bg-neutral-950/80 flex items-center justify-center mb-5 border border-neutral-800 shadow-inner group-hover:scale-110 transition-transform">
                  {feat.icon}
                </div>
                <h3 className="text-lg font-bold mb-3">{feat.title}</h3>
                <p className="text-sm text-neutral-400 leading-relaxed">{feat.description}</p>
              </motion.div>
            ))}
          </div>
        </div>
      </section>


      {/* System Architecture & Data Flow Section */}
      <section id="architecture" className="py-24 border-t border-neutral-200/5 dark:border-neutral-900 bg-neutral-950/40 relative">
        <div className="w-[90%] max-w-6xl mx-auto">
          <div className="text-center mb-16">
            <h2 className="text-3xl md:text-5xl font-bold tracking-tight mb-4">Project Architecture & Pipeline</h2>
            <p className="text-neutral-400 max-w-2xl mx-auto">
              An adaptive Retrieval-Augmented Generation pipeline that transforms indexed documents into relevant evidence and source-backed answers.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-6">
            {/* Phase 1 */}
            <div className="flex flex-col h-full p-6 rounded-2xl border border-neutral-800 bg-neutral-900/20 backdrop-blur-sm relative">
              <span className="text-xs font-bold text-indigo-400 mb-1">Phase 01</span>
              <h3 className="text-sm font-bold text-neutral-200 uppercase tracking-wider mb-4">Authentication & Ingestion</h3>
              <p className="text-xs text-neutral-400 leading-relaxed mb-6">
                Connect Google Drive through read-only OAuth access. Extract supported documents and preserve file-level metadata.
              </p>
              <div className="flex flex-wrap gap-1.5 mt-auto">
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">Google Drive API</span>
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">OAuth 2.0</span>
              </div>
            </div>

            {/* Phase 2 */}
            <div className="flex flex-col h-full p-6 rounded-2xl border border-neutral-800 bg-neutral-900/20 backdrop-blur-sm relative">
              <span className="text-xs font-bold text-indigo-400 mb-1">Phase 02</span>
              <h3 className="text-sm font-bold text-neutral-200 uppercase tracking-wider mb-4">Contextual Chunking</h3>
              <p className="text-xs text-neutral-400 leading-relaxed mb-6">
                Split documents into structure-aware passages with token overlap and contextual metadata enrichment.
              </p>
              <div className="flex flex-wrap gap-1.5 mt-auto">
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">Structure-aware</span>
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">Token-based</span>
              </div>
            </div>

            {/* Phase 3 */}
            <div className="flex flex-col h-full p-6 rounded-2xl border border-neutral-800 bg-neutral-900/20 backdrop-blur-sm relative">
              <span className="text-xs font-bold text-indigo-400 mb-1">Phase 03</span>
              <h3 className="text-sm font-bold text-neutral-200 uppercase tracking-wider mb-4">Hybrid Indexing</h3>
              <p className="text-xs text-neutral-400 leading-relaxed mb-6">
                Generate dense embeddings and maintain user-specific FAISS indexes alongside BM25 sparse retrieval.
              </p>
              <div className="flex flex-wrap gap-1.5 mt-auto">
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">FAISS</span>
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">BM25</span>
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">Embeddings</span>
              </div>
            </div>

            {/* Phase 4 */}
            <div className="flex flex-col h-full p-6 rounded-2xl border border-neutral-800 bg-neutral-900/20 backdrop-blur-sm relative">
              <span className="text-xs font-bold text-indigo-400 mb-1">Phase 04</span>
              <h3 className="text-sm font-bold text-neutral-200 uppercase tracking-wider mb-4">Adaptive Retrieval</h3>
              <p className="text-xs text-neutral-400 leading-relaxed mb-6">
                Classify queries, apply metadata filters, combine retrieval results through Reciprocal Rank Fusion and optionally rerank relevant passages when enabled.
              </p>
              <div className="flex flex-wrap gap-1.5 mt-auto">
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">Adaptive Routing</span>
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">RRF</span>
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">Cross-Encoder</span>
              </div>
            </div>

            {/* Phase 5 */}
            <div className="flex flex-col h-full p-6 rounded-2xl border border-neutral-800 bg-neutral-900/20 backdrop-blur-sm relative sm:col-span-2 lg:col-span-1">
              <span className="text-xs font-bold text-indigo-400 mb-1">Phase 05</span>
              <h3 className="text-sm font-bold text-neutral-200 uppercase tracking-wider mb-4">Grounded Generation</h3>
              <p className="text-xs text-neutral-400 leading-relaxed mb-6">
                Construct evidence-based context, generate answers with citations and progressively stream responses to the user.
              </p>
              <div className="flex flex-wrap gap-1.5 mt-auto">
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">LLM</span>
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">Citations</span>
                <span className="text-[9px] bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">SSE</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* How It Works Section */}
      <section id="how-it-works" className="py-24 border-t border-neutral-200/5 dark:border-neutral-900 bg-neutral-950/40 relative">
        <div className="w-[90%] max-w-6xl mx-auto">
          <div className="text-center mb-16">
            <h2 className="text-3xl md:text-5xl font-bold tracking-tight mb-4 text-neutral-100">How It Works</h2>
            <p className="text-neutral-400 max-w-2xl mx-auto">
              Connect your documents and start exploring them in three simple steps.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-8 relative">
            {/* Step 1 */}
            <div className="flex flex-col h-full p-8 rounded-2xl border border-neutral-800 bg-neutral-900/20 backdrop-blur-sm relative overflow-hidden group hover:border-neutral-700/50 transition-all duration-300">
              <div className="absolute -top-6 -right-6 text-8xl font-black text-neutral-800/5 select-none group-hover:text-indigo-500/10 transition-colors duration-300">
                01
              </div>
              <div className="w-12 h-12 rounded-xl bg-indigo-500/10 flex items-center justify-center mb-6 border border-indigo-500/20 text-indigo-400">
                <Key className="w-6 h-6" />
              </div>
              <h3 className="text-xl font-bold mb-3 text-neutral-100">1. Connect Google Drive</h3>
              <p className="text-sm text-neutral-400 leading-relaxed mb-6">
                Authenticate using Google OAuth and grant read-only access to supported Drive documents.
              </p>
              <div className="mt-auto pt-4 border-t border-neutral-800/40 text-xs text-neutral-500">
                OAuth 2.0 · Read-only access
              </div>
            </div>

            {/* Step 2 */}
            <div className="flex flex-col h-full p-8 rounded-2xl border border-neutral-800 bg-neutral-900/20 backdrop-blur-sm relative overflow-hidden group hover:border-neutral-700/50 transition-all duration-300">
              <div className="absolute -top-6 -right-6 text-8xl font-black text-neutral-800/5 select-none group-hover:text-cyan-500/10 transition-colors duration-300">
                02
              </div>
              <div className="w-12 h-12 rounded-xl bg-cyan-500/10 flex items-center justify-center mb-6 border border-cyan-500/20 text-cyan-400">
                <RefreshCw className="w-6 h-6" />
              </div>
              <h3 className="text-xl font-bold mb-3 text-neutral-100">2. Process & Index</h3>
              <p className="text-sm text-neutral-400 leading-relaxed mb-6">
                Extract document content, create contextual chunks and build user-specific search indexes.
              </p>
              <div className="mt-auto pt-4 border-t border-neutral-800/40 text-xs text-neutral-500">
                Contextual chunking · Hybrid indexing
              </div>
            </div>

            {/* Step 3 */}
            <div className="flex flex-col h-full p-8 rounded-2xl border border-neutral-800 bg-neutral-900/20 backdrop-blur-sm relative overflow-hidden group hover:border-neutral-700/50 transition-all duration-300">
              <div className="absolute -top-6 -right-6 text-8xl font-black text-neutral-800/5 select-none group-hover:text-emerald-500/10 transition-colors duration-300">
                03
              </div>
              <div className="w-12 h-12 rounded-xl bg-emerald-500/10 flex items-center justify-center mb-6 border border-emerald-500/20 text-emerald-400">
                <MessageSquare className="w-6 h-6" />
              </div>
              <h3 className="text-xl font-bold mb-3 text-neutral-100">3. Ask & Explore</h3>
              <p className="text-sm text-neutral-400 leading-relaxed mb-6">
                Ask natural-language questions and receive context-aware answers with references to relevant source documents.
              </p>
              <div className="mt-auto pt-4 border-t border-neutral-800/40 text-xs text-neutral-500">
                Adaptive RAG · Source citations
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="py-12 border-t border-neutral-200/5 dark:border-neutral-900 text-center text-sm text-neutral-400">
        <div className="w-[90%] max-w-6xl mx-auto flex flex-col md:flex-row items-center justify-between gap-6">
          <div className="flex items-center">
            <span className="font-bold tracking-tight text-neutral-200">IntelliDocs</span>
          </div>
          <p>© {new Date().getFullYear()} IntelliDocs.</p>
          <div className="flex gap-6">
            <Link href="#features" className="hover:text-neutral-200">Features</Link>
            <Link href="#architecture" className="hover:text-neutral-200">Architecture</Link>
            <Link href="/privacy" className="hover:text-neutral-200">Privacy Policy</Link>
            <Link href="/terms" className="hover:text-neutral-200">Terms of Service</Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
