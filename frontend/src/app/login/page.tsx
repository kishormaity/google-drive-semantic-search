'use client';

import React, { useState, useEffect } from 'react';
import { useRouter } from 'next/navigation';
import Link from 'next/link';
import { Loader2, AlertCircle } from 'lucide-react';
import { motion } from 'framer-motion';
import { useAuthStore } from '../../store';

const GoogleIcon = () => (
  <svg className="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="currentColor">
    <path
      d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"
      fill="#4285F4"
    />
    <path
      d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
      fill="#34A853"
    />
    <path
      d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.06H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.94l2.85-2.22.81-.63z"
      fill="#FBBC05"
    />
    <path
      d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.06l3.66 2.84c.87-2.6 3.3-4.52 6.16-4.52z"
      fill="#EA4335"
    />
  </svg>
);

export default function LoginPage() {
  const router = useRouter();
  const { login, isAuthenticated, isLoading, error, clearError, cancelLogin } = useAuthStore();
  const [formError, setFormError] = useState<string | null>(null);

  // Redirect if already authenticated
  useEffect(() => {
    if (isAuthenticated) {
      router.push('/chat');
    }
  }, [isAuthenticated, router]);

  // Clean errors on mount
  useEffect(() => {
    clearError();
  }, [clearError]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);
    clearError();

    // Call login with blank email to trigger multi-account Google selection
    const success = await login('');
    if (success) {
      router.push('/chat');
    }
  };

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-50 flex items-center justify-center p-4 relative overflow-hidden">
      {/* Top Navbar */}
      <header className="absolute top-0 left-0 right-0 w-full z-50 border-b border-neutral-800/40 bg-neutral-950/40 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          <Link href="/" className="flex items-center">
            <span className="font-bold tracking-tight text-lg text-neutral-50 hover:text-cyan-400 transition-colors">IntelliDocs</span>
          </Link>
          <div className="flex items-center gap-6">
            <Link href="/" className="text-sm font-medium text-neutral-400 hover:text-neutral-200 transition-colors">
              Back to Home
            </Link>
            <Link 
              href="/signup" 
              className="bg-indigo-600 hover:bg-indigo-700 text-white rounded-xl py-2 px-4 text-sm font-medium shadow-md shadow-indigo-600/10 transition-all hover:scale-[1.02]"
            >
              Sign Up
            </Link>
          </div>
        </div>
      </header>

      {/* Background ambient glows */}
      <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[600px] h-[600px] bg-indigo-600/5 rounded-full blur-[120px] pointer-events-none" />
      <div className="absolute bottom-0 right-1/4 w-[400px] h-[400px] bg-cyan-600/5 rounded-full blur-[100px] pointer-events-none" />

      <motion.div 
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="w-full max-w-md"
      >
        {/* Header */}
        <div className="text-center mb-8">
          <Link href="/" className="inline-flex items-center mb-4 group">
            <span className="font-bold tracking-tight text-lg group-hover:text-cyan-400 transition-colors">IntelliDocs</span>
          </Link>
          <h1 className="text-2xl font-bold tracking-tight">Welcome Back</h1>
          <p className="text-sm text-neutral-400 mt-2">Sign in with Google to sync and query your Drive files</p>
        </div>

        {/* Card */}
        <div className="bg-neutral-900/60 border border-neutral-800/80 rounded-2xl p-8 backdrop-blur-xl shadow-2xl relative">
          <form onSubmit={handleSubmit} className="flex flex-col gap-6">
            {/* Error alerts */}
            {(formError || error) && (
              <motion.div 
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                className="bg-red-500/10 border border-red-500/20 text-red-400 text-sm p-4 rounded-xl flex items-start gap-3"
              >
                <AlertCircle className="w-5 h-5 flex-shrink-0 mt-0.5" />
                <span>{formError || error}</span>
              </motion.div>
            )}

            {/* Submit Button */}
            <button 
              type="submit"
              disabled={isLoading}
              className="w-full bg-indigo-600 hover:bg-indigo-700 disabled:bg-indigo-800/50 text-white py-3.5 rounded-xl font-medium text-sm flex items-center justify-center gap-2.5 transition-all hover:scale-[1.01] cursor-pointer shadow-lg shadow-indigo-600/20 mt-2"
            >
              {isLoading ? (
                <>
                  <Loader2 className="w-4.5 h-4.5 animate-spin" /> Connecting to Google Drive...
                </>
              ) : (
                <>
                  <GoogleIcon /> Continue with Google
                </>
              )}
            </button>

            {isLoading && (
              <button
                type="button"
                onClick={cancelLogin}
                className="w-full border border-neutral-800 hover:bg-neutral-800/40 text-neutral-400 py-3.5 rounded-xl font-medium text-sm flex items-center justify-center gap-2.5 transition-all cursor-pointer mt-1"
              >
                Cancel Connection
              </button>
            )}
          </form>

          {/* Additional links */}
          <div className="text-center mt-6 text-sm text-neutral-400 border-t border-neutral-800/40 pt-6 space-y-2">
            <div>
              Don&apos;t have an account? <Link href="/signup" className="text-indigo-400 hover:text-indigo-300 font-medium transition-colors">Sign Up with Google</Link>
            </div>
            <div className="flex justify-center gap-4 text-xs text-neutral-500">
              <Link href="/privacy" className="hover:text-neutral-300 transition-colors">Privacy Policy</Link>
              <span>&middot;</span>
              <Link href="/terms" className="hover:text-neutral-300 transition-colors">Terms of Service</Link>
            </div>
          </div>
        </div>
      </motion.div>
    </div>
  );
}
