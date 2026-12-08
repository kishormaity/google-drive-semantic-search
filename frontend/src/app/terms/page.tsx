import type { Metadata } from 'next';
import Link from 'next/link';

export const metadata: Metadata = {
  title: 'Terms of Service — IntelliDocs',
  description: 'Terms of Service for using IntelliDocs.',
};

export default function TermsOfServicePage() {
  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-100 py-16 px-6">
      <div className="max-w-4xl mx-auto space-y-8">
        <header className="border-b border-neutral-800 pb-6">
          <Link href="/" className="text-sm text-indigo-400 hover:text-indigo-300 transition-colors">
            &larr; Back to IntelliDocs
          </Link>
          <h1 className="text-3xl font-bold tracking-tight mt-4">Terms of Service</h1>
          <p className="text-sm text-neutral-400 mt-2">
            Effective Date: December 8, 2026 &middot; Application: https://intellidocs-nu.vercel.app
          </p>
        </header>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">1. Description of Service</h2>
          <p>
            IntelliDocs is an AI-assisted semantic search and Retrieval-Augmented Generation (RAG) application that indexes authorized Google Drive documents and answers questions with source citations.
          </p>
        </section>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">2. User Eligibility &amp; Authorized Access</h2>
          <p>
            You must be legally permitted to use Google OAuth and only connect Google Drive accounts and documents that you are authorized to access and process.
          </p>
        </section>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">3. Acceptable Use</h2>
          <p>
            You agree not to misuse IntelliDocs, attempt unauthorized access to other users&apos; workspaces, circumvent rate limits or authentication controls, or upload/process unlawful content.
          </p>
        </section>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">4. AI-Generated Responses &amp; Third-Party Dependencies</h2>
          <p>
            Responses are generated using retrieved document excerpts and third-party LLM APIs (Groq, Google Gemini). AI-generated outputs may contain inaccuracies or omissions; you are responsible for verifying critical information against the cited source documents.
          </p>
        </section>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">5. Service Availability &amp; Limitation of Liability</h2>
          <p>
            IntelliDocs is provided on an &ldquo;as is&rdquo; and &ldquo;as available&rdquo; basis without warranties of any kind. To the maximum extent permitted by law, the maintainers shall not be liable for any indirect, incidental, or consequential damages arising from your use of the service.
          </p>
        </section>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">6. Account Termination &amp; Contact</h2>
          <p>
            You may stop using IntelliDocs and revoke Google OAuth access at any time via your Google Account settings. For questions, contact{' '}
            <a href="mailto:kishormaity2004@gmail.com" className="text-indigo-400 hover:text-indigo-300 underline">
              kishormaity2004@gmail.com
            </a>.
          </p>
        </section>

        <footer className="border-t border-neutral-800 pt-6 flex gap-6 text-sm text-neutral-400">
          <Link href="/privacy" className="hover:text-neutral-200">Privacy Policy</Link>
          <Link href="/login" className="hover:text-neutral-200">Sign In</Link>
        </footer>
      </div>
    </div>
  );
}
