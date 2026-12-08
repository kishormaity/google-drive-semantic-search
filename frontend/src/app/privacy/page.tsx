import type { Metadata } from 'next';
import Link from 'next/link';

export const metadata: Metadata = {
  title: 'Privacy Policy — IntelliDocs',
  description: 'Privacy Policy and Google API Services User Data Policy disclosure for IntelliDocs.',
};

export default function PrivacyPolicyPage() {
  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-100 py-16 px-6">
      <div className="max-w-4xl mx-auto space-y-8">
        <header className="border-b border-neutral-800 pb-6">
          <Link href="/" className="text-sm text-indigo-400 hover:text-indigo-300 transition-colors">
            &larr; Back to IntelliDocs
          </Link>
          <h1 className="text-3xl font-bold tracking-tight mt-4">Privacy Policy</h1>
          <p className="text-sm text-neutral-400 mt-2">
            Effective Date: December 8, 2026 &middot; Application: https://intellidocs-nu.vercel.app
          </p>
        </header>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">1. Information Collected &amp; Google User Data Accessed</h2>
          <p>
            When you sign in with Google OAuth 2.0, IntelliDocs requests only the following read-only permissions:
          </p>
          <ul className="list-disc pl-6 space-y-1 text-neutral-300">
            <li><code className="text-indigo-300">https://www.googleapis.com/auth/drive.readonly</code> — to list and read supported documents from your Google Drive for indexing and search.</li>
            <li><code className="text-indigo-300">https://www.googleapis.com/auth/userinfo.email</code> and <code className="text-indigo-300">userinfo.profile</code> — to identify your workspace, isolate your index, and display your account profile.</li>
          </ul>
          <p>IntelliDocs never collects or stores your Google password.</p>
        </section>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">2. Document Processing, Browser Inference &amp; Storage</h2>
          <p>
            In browser inference mode, neural embeddings (<code className="text-indigo-300">Xenova/all-MiniLM-L6-v2</code>) and cross-encoder reranking (<code className="text-indigo-300">Xenova/ms-marco-MiniLM-L-6-v2</code>) execute locally inside your browser via WebAssembly (ONNX Runtime Web).
          </p>
          <p>
            Extracted document chunks, FAISS vector indexes, <code className="text-indigo-300">index_manifest.json</code>, OAuth tokens, and conversation histories are stored in per-user isolated directories on the backend server, protected by HMAC-SHA256 session tokens.
          </p>
        </section>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">3. Third-Party LLM Providers</h2>
          <p>
            When you submit a question that requires answer generation, your query and the relevant retrieved document excerpts are transmitted to configured third-party LLM providers (Groq, with Google Gemini as fallback) solely to generate grounded responses with citations.
          </p>
        </section>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">4. Google API Services User Data Policy &amp; AI/ML Training</h2>
          <p>
            IntelliDocs&apos;s use and transfer to any other app of information received from Google APIs will adhere to the{' '}
            <a
              href="https://developers.google.com/terms/api-services-user-data-policy"
              target="_blank"
              rel="noopener noreferrer"
              className="text-indigo-400 hover:text-indigo-300 underline"
            >
              Google API Services User Data Policy
            </a>
            , including the Limited Use requirements.
          </p>
          <p>
            Google Workspace data accessed through IntelliDocs is not used to train generalized or non-personalized AI/ML models.
          </p>
        </section>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">5. Data Retention, Security &amp; Access Revocation</h2>
          <p>
            You may revoke IntelliDocs&apos;s access to your Google Account at any time from your{' '}
            <a
              href="https://myaccount.google.com/permissions"
              target="_blank"
              rel="noopener noreferrer"
              className="text-indigo-400 hover:text-indigo-300 underline"
            >
              Google Account Permissions
            </a>{' '}
            page. Cloud-hosted backend instances using ephemeral storage automatically clear local workspace files upon container restart.
          </p>
        </section>

        <section className="space-y-3 text-neutral-300 leading-relaxed">
          <h2 className="text-xl font-semibold text-neutral-100">6. Contact</h2>
          <p>
            For privacy questions or data deletion requests, contact{' '}
            <a href="mailto:kishormaity2004@gmail.com" className="text-indigo-400 hover:text-indigo-300 underline">
              kishormaity2004@gmail.com
            </a>.
          </p>
        </section>

        <footer className="border-t border-neutral-800 pt-6 flex gap-6 text-sm text-neutral-400">
          <Link href="/terms" className="hover:text-neutral-200">Terms of Service</Link>
          <Link href="/login" className="hover:text-neutral-200">Sign In</Link>
        </footer>
      </div>
    </div>
  );
}
