// Types mirror paperlens/api/schemas.py and store.py return shapes.

export interface AnalyzeResponse {
  run_id: string;
  status: string;
}

export interface RunStatus {
  id: string;
  paper_id?: string | null;
  status?: string | null; // queued | ingesting | reviewing | done | failed
  publishability?: string | null;
  factual?: boolean | null;
  fact_score?: number | null;
  suggestions?: string | null;
  elapsed_s?: number | null;
  qa_tokens?: number | null;
  error?: string | null;
}

// list_runs joins papers(title, filename)
export interface RunListItem {
  id: string;
  created_at?: string;
  status?: string | null;
  publishability?: string | null;
  factual?: boolean | null;
  fact_score?: number | null;
  elapsed_s?: number | null;
  papers?: { title?: string; filename?: string } | null;
}

// retrieval_traces rows
export interface Trace {
  id: string;
  run_id: string;
  reviewer?: string | null;
  section?: string | null;
  query?: string | null;
  sub_query?: string | null;
  chunk_ids?: string[] | null;
  scores?: unknown;
  answer?: string | null;
  latency_ms?: number | null;
  created_at?: string;
}

export interface EvalScores {
  status: string; // no_eval_yet | done
  faithfulness?: number | null;
  answer_relevancy?: number | null;
  sample_size?: number | null;
}

export const TERMINAL_STATUSES = ["done", "failed"];
export function isTerminal(status?: string | null): boolean {
  return !!status && TERMINAL_STATUSES.includes(status);
}
