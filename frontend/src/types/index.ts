export interface SourceCitation {
  citation_id: number;
  file_id: string;
  file_name: string;
  chunk_id: string | number;
  section_title?: string;
  page_number?: number | null;
  source_url?: string | null;
  evidence_text: string;
}

export interface Message {
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  sources?: SourceCitation[];
  trace?: Record<string, unknown>;
}

export interface Conversation {
  id: string;
  title: string;
  messages: Message[];
  createdAt: string;
  updatedAt: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
}

export interface User {
  email: string;
  name?: string;
  picture?: string;
}

export interface ModelConfig {
  model: string;
  temperature: number;
  retrieval_count: number;
  evaluation_enabled: boolean;
  search_strategy: 'similarity' | 'mmr' | 'threshold';
  retrieval_mode?: string;
  confidence_threshold: number;
  prompt_template: string;
  max_context_length: number;
}
