"use client";

import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import type { Trace } from "@/lib/types";
import { Stat } from "@/components/ui";

/** Pipeline phases in order. `status` from the API maps onto one of these; earlier
 *  phases render as complete, the current one pulses, later ones stay dim. */
const PHASES = [
  { key: "queued", label: "Queued", desc: "Waiting for a worker to pick up the run." },
  { key: "ingesting", label: "Ingesting", desc: "Parsing the PDF and embedding chunks into pgvector." },
  { key: "reviewing", label: "Reviewing", desc: "Reviewers are querying retrieval and critiquing the paper." },
];

function fmtElapsed(s: number): string {
  const m = Math.floor(s / 60);
  return `${m}:${String(s % 60).padStart(2, "0")}`;
}

/** Live processing view. During `reviewing` the backend streams retrieval_traces
 *  rows as it works, so we surface a running query count, chunks pulled, a ticking
 *  timer, and a feed of the most recent retrievals — the wait shows real activity
 *  instead of a bare spinner. */
export function Processing({
  status,
  traces,
}: {
  status?: string | null;
  traces: Trace[] | null;
}) {
  const reduce = useReducedMotion();
  const [elapsed, setElapsed] = useState(0);
  const feedRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const t = setInterval(() => setElapsed((e) => e + 1), 1000);
    return () => clearInterval(t);
  }, []);

  const foundIdx = PHASES.findIndex((p) => p.key === status);
  const activeIdx = foundIdx < 0 ? 0 : foundIdx;
  const reviewing = status === "reviewing";

  const all = traces ?? [];
  // Chronological, capped: newest question lands at the BOTTOM and the box grows
  // downward (kept to the last N so the DOM/animation stay light).
  const feed = all.slice(-40);
  const chunks = all.reduce((n, t) => n + (t.chunk_ids?.length ?? 0), 0);

  // Keep the newest question in view as the list grows downward.
  useEffect(() => {
    const el = feedRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [feed.length]);

  return (
    <div className="grid gap-4">
      {/* Phase stepper */}
      <div className="glass p-5 overflow-hidden">
        <div className="flex items-center gap-2">
          {PHASES.map((p, i) => {
            const done = i < activeIdx;
            const active = i === activeIdx;
            const lit = done || active;
            const color = lit ? "var(--lime)" : "var(--fg-dim)";
            return (
              <div key={p.key} className="flex items-center gap-2 flex-1 min-w-0">
                <span className="relative grid place-items-center w-5 h-5 flex-none">
                  {active && (
                    <span
                      className="absolute inset-0 rounded-full pulse"
                      style={{ background: "var(--lime)", filter: "blur(6px)", opacity: 0.6 }}
                    />
                  )}
                  <span
                    className="relative w-2.5 h-2.5 rounded-full"
                    style={{ background: color, boxShadow: lit ? `0 0 8px ${color}` : "none" }}
                  />
                </span>
                <span
                  className="text-sm font-medium truncate"
                  style={{ color: active ? "var(--fg)" : "var(--fg-dim)" }}
                >
                  {p.label}
                </span>
                {i < PHASES.length - 1 && (
                  <span
                    className="h-px flex-1 min-w-3"
                    style={{ background: done ? "var(--lime)" : "var(--line-soft)" }}
                  />
                )}
              </div>
            );
          })}
        </div>
        <div className="text-sm text-[var(--fg-muted)] mt-3">
          {PHASES[activeIdx]?.desc}
        </div>
      </div>

      {/* Live counters */}
      <div className="grid grid-cols-3 gap-3">
        <Stat label="Elapsed" value={fmtElapsed(elapsed)} />
        <Stat label="Queries run" value={reviewing ? all.length : "—"} />
        <Stat label="Chunks pulled" value={reviewing && chunks ? chunks : "—"} />
      </div>

      {/* Reviewer questions — a fixed-height box that fills DOWNWARD as each new
          question streams in (never a sideways-scrolling row). */}
      {reviewing && (
        <div className="glass p-4 min-w-0">
          <div className="flex items-center justify-between mb-3">
            <div className="text-[11px] uppercase tracking-[0.14em] text-[var(--fg-dim)]">
              Reviewer questions
            </div>
            <span className="flex items-center gap-1.5 text-xs mono text-[var(--fg-dim)]">
              <span
                className="w-1.5 h-1.5 rounded-full pulse"
                style={{ background: "var(--lime)" }}
              />
              streaming
            </span>
          </div>

          {feed.length === 0 ? (
            <div className="flex items-center gap-2 text-sm text-[var(--fg-muted)]">
              <span
                className="spin inline-block w-3.5 h-3.5 rounded-full border-2"
                style={{ borderColor: "rgba(15,23,42,0.12)", borderTopColor: "var(--lime)" }}
              />
              Reviewers are formulating questions…
            </div>
          ) : (
            <div
              ref={feedRef}
              className="grid gap-2 max-h-[340px] overflow-y-auto overflow-x-hidden pr-1"
            >
              <AnimatePresence initial={false}>
                {feed.map((t, i) => (
                  <motion.div
                    key={t.id}
                    initial={reduce ? false : { opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
                    className="glass-2 px-3 py-2.5 flex items-start gap-3 min-w-0"
                  >
                    <span
                      className="mono text-[11px] leading-5 flex-none tabular-nums"
                      style={{ color: "var(--lime)" }}
                    >
                      {String(i + 1).padStart(2, "0")}
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="text-sm leading-snug break-words line-clamp-2">
                        {t.sub_query || t.query || "query"}
                      </div>
                      <div className="text-xs text-[var(--fg-dim)] mono mt-1 break-words">
                        {[
                          t.reviewer,
                          t.section,
                          t.chunk_ids?.length && `${t.chunk_ids.length} chunks`,
                          t.latency_ms != null && `${t.latency_ms}ms`,
                        ]
                          .filter(Boolean)
                          .join(" · ")}
                      </div>
                    </div>
                  </motion.div>
                ))}
              </AnimatePresence>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
