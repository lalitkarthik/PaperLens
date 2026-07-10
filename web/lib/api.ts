import type {
  AnalyzeResponse,
  RunListItem,
  RunStatus,
  Trace,
} from "./types";
import {
  DEMO_MODE,
  demoAnalyze,
  demoDeleteRun,
  demoGetRun,
  demoGetTraces,
  demoListRuns,
} from "./demo";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8077";

async function j<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`${res.status} ${res.statusText}${body ? `: ${body}` : ""}`);
  }
  return res.json() as Promise<T>;
}

export interface HealthResponse {
  status: string;
  missing_env: string[];
}

// In DEMO_MODE every call is served from canned data (lib/demo.ts) with no
// network — the app runs standalone. Flip NEXT_PUBLIC_DEMO_MODE=0 for the real
// FastAPI backend.
export const api = {
  health: (): Promise<HealthResponse> =>
    DEMO_MODE
      ? Promise.resolve({ status: "ok", missing_env: [] })
      : fetch(`${API_BASE}/health`, { cache: "no-store" }).then(j<HealthResponse>),

  analyze: (form: FormData): Promise<AnalyzeResponse> =>
    DEMO_MODE
      ? demoAnalyze(form)
      : fetch(`${API_BASE}/analyze`, { method: "POST", body: form }).then(
          j<AnalyzeResponse>,
        ),

  listRuns: (limit = 20): Promise<RunListItem[]> =>
    DEMO_MODE
      ? demoListRuns(limit)
      : fetch(`${API_BASE}/runs?limit=${limit}`, { cache: "no-store" }).then(
          j<RunListItem[]>,
        ),

  getRun: (id: string): Promise<RunStatus> =>
    DEMO_MODE
      ? demoGetRun(id)
      : fetch(`${API_BASE}/runs/${id}`, { cache: "no-store" }).then(j<RunStatus>),

  getTraces: (id: string): Promise<Trace[]> =>
    DEMO_MODE
      ? demoGetTraces(id)
      : fetch(`${API_BASE}/runs/${id}/traces`, { cache: "no-store" }).then(
          j<Trace[]>,
        ),

  deleteRun: async (id: string) => {
    if (DEMO_MODE) return demoDeleteRun(id);
    const res = await fetch(`${API_BASE}/runs/${id}`, { method: "DELETE" });
    if (!res.ok && res.status !== 204) {
      throw new Error(`${res.status} ${res.statusText}`);
    }
  },
};
