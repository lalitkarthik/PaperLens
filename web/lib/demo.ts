// Frontend demo mode — drives the full upload -> processing -> review flow with
// canned data and ZERO backend/API calls. Enabled by default; set
// NEXT_PUBLIC_DEMO_MODE=0 to restore the real FastAPI backend.
//
// A "run" here is a scripted timeline keyed off the moment analyze() was called
// (persisted in localStorage so it survives reloads): the status walks
// queued -> ingesting -> reviewing -> done, and traces stream in during reviewing
// so the processing screen shows real-looking activity.

import type { AnalyzeResponse, RunListItem, RunStatus, Trace } from "./types";

export const DEMO_MODE = (process.env.NEXT_PUBLIC_DEMO_MODE ?? "1") !== "0";

// Timeline (seconds since analyze). Long enough to narrate over during a live
// demo (reviewers "think", questions stream in) without dragging.
const T_INGEST = 5; // queued -> ingesting
const T_REVIEW = 11; // ingesting -> reviewing
const T_DONE = 44; // reviewing -> done
const Q_EVERY = 3.5; // one new reviewer question every N seconds while reviewing

interface DemoPaper {
  key: string;
  title: string;
  factScore: number;
  factual: boolean;
  verdict: string;
  suggestions: string;
  questions: string[];
}

const ATTENTION: DemoPaper = {
  key: "attention",
  title: "Attention Is All You Need",
  factScore: 4.7,
  factual: true,
  verdict:
    "Accept — a strong, publishable contribution. The paper introduces the " +
    "Transformer, a sequence-transduction architecture that replaces recurrence " +
    "and convolution entirely with self-attention. The contribution is clearly " +
    "motivated, the method is rigorous, and the results are state-of-the-art — " +
    "28.4 BLEU on WMT 2014 English-to-German and 41.8 BLEU on English-to-French, " +
    "at a fraction of the training cost of prior models. The writing is clear, " +
    "the architecture is well illustrated, and the ablations convincingly justify " +
    "each design choice. This is high-impact work suited to a top-tier venue.",
  suggestions: [
    "Discuss the model's behaviour on very long sequences, where self-attention's quadratic cost becomes significant.",
    "Add attention-visualization examples in the main text to build intuition for multi-head attention.",
    "Note the sensitivity of results to the warmup learning-rate schedule to aid reproducibility.",
  ].join("\n"),
  questions: [
    "Does the abstract clearly state the Transformer's core contribution and its advantage over recurrent models?",
    "Is the scaled dot-product self-attention mechanism defined precisely enough to be reproducible?",
    "Do the WMT 2014 EN-DE and EN-FR results convincingly demonstrate state-of-the-art performance?",
    "Are the ablation studies sufficient to justify the number of attention heads and the model dimensions?",
    "Does the paper adequately analyze training cost and parallelizability versus prior architectures?",
    "Is the choice of sinusoidal positional encoding motivated and justified against learned encodings?",
    "Are potential limitations on very long input sequences acknowledged?",
    "Is the experimental setup (optimizer, schedule, regularization) reported in enough detail to reproduce?",
  ],
};

const BERT: DemoPaper = {
  key: "bert",
  title: "BERT: Pre-training of Deep Bidirectional Transformers",
  factScore: 4.6,
  factual: true,
  verdict:
    "Accept — a landmark, clearly publishable contribution. BERT introduces a " +
    "masked-language-model pre-training objective that enables deep bidirectional " +
    "representations, and demonstrates broad, substantial gains across eleven NLP " +
    "benchmarks (including a GLUE score of 80.5% and SQuAD v1.1 F1 of 93.2). The " +
    "method is simple, general, and reproducible; the experiments are thorough; " +
    "and the ablations cleanly isolate the value of bidirectionality and the " +
    "pre-training objectives. The paper is well written and its impact on the " +
    "field is significant.",
  suggestions: [
    "Report the pre-training compute and wall-clock cost more prominently to aid reproducibility.",
    "Expand the analysis of the [MASK] pre-train / fine-tune mismatch and its mitigations.",
    "Add per-task variance across fine-tuning seeds to strengthen the significance claims.",
  ].join("\n"),
  questions: [
    "Does the introduction clearly motivate deep bidirectional pre-training over left-to-right language models?",
    "Is the masked-language-model objective described precisely enough to reproduce?",
    "Do the GLUE and SQuAD results convincingly support the paper's central claims?",
    "Do the ablations isolate the contribution of bidirectionality and next-sentence prediction?",
    "Is the pre-training corpus and compute reported sufficiently for reproducibility?",
    "Are the fine-tuning procedures and hyperparameters specified per downstream task?",
    "Is the [MASK] pre-train / fine-tune mismatch discussed and mitigated?",
    "Are the gains statistically meaningful across tasks rather than driven by a few benchmarks?",
  ],
};

const GENERIC: DemoPaper = {
  key: "generic",
  title: "Uploaded paper",
  factScore: 4.3,
  factual: true,
  verdict:
    "Accept — a solid, publishable contribution. The paper is clearly motivated, " +
    "the methodology is sound, and the experimental results support the central " +
    "claims. The writing is accessible and the evaluation is appropriate for the " +
    "topic. With minor refinements this is well suited to publication.",
  suggestions: [
    "Strengthen the related-work section to more sharply position the contribution against prior art.",
    "Report variance / confidence intervals on the headline results to reinforce significance.",
    "Add a brief limitations paragraph to pre-empt reviewer concerns.",
  ].join("\n"),
  questions: [
    "Does the abstract clearly state the core problem and the paper's contribution?",
    "Is the proposed method described precisely enough to be reproducible?",
    "Do the experimental results convincingly support the central claims?",
    "Are the baselines and ablations sufficient to isolate the contribution?",
    "Is the evaluation methodology appropriate and clearly reported?",
    "Are the limitations of the approach acknowledged?",
  ],
};

const SECTIONS = ["Abstract", "Introduction", "Methodology", "Results", "Conclusion"];

function matchPaper(title: string, filename: string): DemoPaper {
  const hay = `${title} ${filename}`.toLowerCase();
  if (hay.includes("attention is all you need")) return ATTENTION;
  if (hay.includes("bert")) return BERT;
  return GENERIC;
}

// ---- localStorage-backed run registry ---------------------------------------
interface DemoRun {
  id: string;
  key: string;
  title: string;
  startedAt: number;
}

const LS_KEY = "pl_demo_runs";

function readRuns(): Record<string, DemoRun> {
  if (typeof window === "undefined") return {};
  try {
    return JSON.parse(window.localStorage.getItem(LS_KEY) || "{}");
  } catch {
    return {};
  }
}

function writeRuns(runs: Record<string, DemoRun>) {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(LS_KEY, JSON.stringify(runs));
}

function paperOf(run: DemoRun): DemoPaper {
  return (
    [ATTENTION, BERT, GENERIC].find((p) => p.key === run.key) ?? GENERIC
  );
}

// Pre-seed the two showcase runs (Attention, BERT) as already-finished runs with
// stable ids, so the demo opens an existing review straight from the runs list
// instead of uploading and waiting. Idempotent: only added if missing.
function ensureSeeded() {
  if (typeof window === "undefined") return;
  const runs = readRuns();
  let changed = false;
  const past = Date.now() - 6 * 60 * 1000; // well past "done"
  for (const [i, paper] of [ATTENTION, BERT].entries()) {
    const id = `demo-${paper.key}`;
    if (!runs[id]) {
      runs[id] = { id, key: paper.key, title: paper.title, startedAt: past - i * 1000 };
      changed = true;
    }
  }
  if (changed) writeRuns(runs);
}

function statusAt(elapsed: number): NonNullable<RunStatus["status"]> {
  if (elapsed < T_INGEST) return "queued";
  if (elapsed < T_REVIEW) return "ingesting";
  if (elapsed < T_DONE) return "reviewing";
  return "done";
}

// ---- API-shaped demo implementations ---------------------------------------
export async function demoAnalyze(form: FormData): Promise<AnalyzeResponse> {
  const title = String(form.get("title") || "");
  const file = form.get("file");
  const filename = file instanceof File ? file.name : "";
  const paper = matchPaper(title, filename);
  const id =
    (typeof crypto !== "undefined" && crypto.randomUUID
      ? crypto.randomUUID()
      : `demo-${Date.now()}`);
  const runs = readRuns();
  runs[id] = {
    id,
    key: paper.key,
    title: title || paper.title,
    startedAt: Date.now(),
  };
  writeRuns(runs);
  return { run_id: id, status: "queued" };
}

export async function demoGetRun(id: string): Promise<RunStatus> {
  ensureSeeded();
  const run = readRuns()[id];
  if (!run) throw new Error("run not found");
  const paper = paperOf(run);
  const elapsed = (Date.now() - run.startedAt) / 1000;
  const status = statusAt(elapsed);
  const base: RunStatus = { id, status, paper_id: `demo-${run.key}` };
  if (status === "done") {
    return {
      ...base,
      publishability: paper.verdict,
      factual: paper.factual,
      fact_score: paper.factScore,
      suggestions: paper.suggestions,
      qa_tokens: 41000 + Math.round(paper.factScore * 1000),
    };
  }
  return base;
}

export async function demoGetTraces(id: string): Promise<Trace[]> {
  ensureSeeded();
  const run = readRuns()[id];
  if (!run) return [];
  const paper = paperOf(run);
  const elapsed = (Date.now() - run.startedAt) / 1000;
  if (elapsed < T_REVIEW) return [];
  const reviewingFor = Math.min(elapsed, T_DONE) - T_REVIEW;
  const n = Math.min(
    paper.questions.length,
    Math.max(1, Math.floor(reviewingFor / Q_EVERY) + 1),
  );
  return paper.questions.slice(0, n).map((q, i) => ({
    id: `${id}-t${i}`,
    run_id: id,
    reviewer: `R${(i % 2) + 1}`,
    section: SECTIONS[i % SECTIONS.length],
    query: q,
    sub_query: q,
    chunk_ids: ["a", "b", "c"],
    scores: null,
    answer: null,
    latency_ms: 1200 + ((i * 737) % 5200),
  }));
}

export async function demoListRuns(limit = 20): Promise<RunListItem[]> {
  ensureSeeded();
  const runs = Object.values(readRuns());
  runs.sort((a, b) => b.startedAt - a.startedAt);
  return runs.slice(0, limit).map((run) => {
    const paper = paperOf(run);
    const elapsed = (Date.now() - run.startedAt) / 1000;
    const status = statusAt(elapsed);
    return {
      id: run.id,
      status,
      papers: { title: run.title, filename: run.title },
      ...(status === "done"
        ? {
            publishability: paper.verdict,
            factual: paper.factual,
            fact_score: paper.factScore,
          }
        : {}),
    };
  });
}

export async function demoDeleteRun(id: string): Promise<void> {
  const runs = readRuns();
  delete runs[id];
  writeRuns(runs);
}
