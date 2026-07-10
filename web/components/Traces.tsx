"use client";

import { useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import type { Trace } from "@/lib/types";

function scorePreview(scores: unknown): string | null {
  if (Array.isArray(scores)) {
    const nums = scores.filter((n) => typeof n === "number") as number[];
    if (nums.length)
      return `${nums.length} scores · top ${Math.max(...nums).toFixed(3)}`;
  }
  return null;
}

function TraceRow({ t, index }: { t: Trace; index: number }) {
  const [open, setOpen] = useState(false);
  const reduce = useReducedMotion();
  const q = t.sub_query || t.query || "(no query)";
  return (
    <div className="glass-2 overflow-hidden">
      <button
        onClick={() => setOpen((v) => !v)}
        className="w-full text-left px-4 py-3 flex items-center gap-3"
      >
        <span
          className="mono text-xs w-6 flex-none"
          style={{ color: "var(--lime)" }}
        >
          {String(index + 1).padStart(2, "0")}
        </span>
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-medium">{q}</div>
          <div className="text-xs text-[var(--fg-dim)] mono mt-0.5 truncate">
            {[t.reviewer, t.section, t.chunk_ids?.length && `${t.chunk_ids.length} chunks`, t.latency_ms != null && `${t.latency_ms}ms`]
              .filter(Boolean)
              .join(" · ")}
          </div>
        </div>
        <motion.span
          animate={{ rotate: open ? 90 : 0 }}
          transition={{ duration: 0.2 }}
          className="text-[var(--fg-dim)] flex-none"
        >
          ›
        </motion.span>
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            initial={reduce ? false : { height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={reduce ? undefined : { height: 0, opacity: 0 }}
            transition={{ duration: 0.28, ease: [0.16, 1, 0.3, 1] }}
            className="overflow-hidden"
          >
            <div className="px-4 pb-4 pt-1 grid gap-3 text-sm border-t border-[var(--line-soft)]">
              {t.query && t.sub_query && t.query !== t.sub_query && (
                <Field label="Parent query" value={t.query} />
              )}
              {scorePreview(t.scores) && (
                <Field label="Retrieval scores" value={scorePreview(t.scores)!} mono />
              )}
              {t.answer && <Field label="Answer" value={t.answer} prose />}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

function Field({
  label,
  value,
  prose,
  mono,
}: {
  label: string;
  value: string;
  prose?: boolean;
  mono?: boolean;
}) {
  return (
    <div>
      <div className="text-[11px] uppercase tracking-[0.14em] text-[var(--fg-dim)] mb-1">
        {label}
      </div>
      <div
        className={`${mono ? "mono text-xs" : "text-sm"} text-[var(--fg-muted)] ${
          prose ? "leading-relaxed whitespace-pre-wrap" : ""
        }`}
      >
        {value}
      </div>
    </div>
  );
}

export function Traces({ traces }: { traces: Trace[] }) {
  if (!traces.length)
    return (
      <div className="glass p-6 text-center text-sm text-[var(--fg-muted)]">
        No retrieval traces recorded for this run.
      </div>
    );
  return (
    <div className="grid gap-2">
      {traces.map((t, i) => (
        <TraceRow key={t.id} t={t} index={i} />
      ))}
    </div>
  );
}
