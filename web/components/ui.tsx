"use client";

import type { ReactNode } from "react";
import { motion, useReducedMotion } from "motion/react";

const STATUS_COLORS: Record<string, string> = {
  queued: "var(--fg-muted)",
  ingesting: "var(--amber)",
  reviewing: "var(--lime)",
  done: "var(--lime)",
  failed: "var(--red)",
  eval_queued: "var(--lime)",
};

export function StatusBadge({ status }: { status?: string | null }) {
  const s = status || "unknown";
  const color = STATUS_COLORS[s] ?? "var(--fg-muted)";
  const active = s === "ingesting" || s === "reviewing" || s === "queued";
  return (
    <span className="badge" style={{ color }}>
      <span
        className={`dot ${active ? "pulse" : ""}`}
        style={{ background: color, boxShadow: `0 0 8px ${color}` }}
      />
      {s}
    </span>
  );
}

export function TrashIcon({ size = 15 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M3 6h18" />
      <path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2" />
      <path d="M6 6l1 14a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-14" />
      <path d="M10 11v6M14 11v6" />
    </svg>
  );
}

export function Spinner() {
  return (
    <span
      className="spin inline-block w-4 h-4 rounded-full border-2"
      style={{
        borderColor: "rgba(15,23,42,0.12)",
        borderTopColor: "var(--lime)",
      }}
    />
  );
}

/** Scroll / mount reveal with stagger via `delay`. Motivated: sequences
 *  content in as the eye lands on it. Collapses to static under reduced motion. */
export function Reveal({
  children,
  delay = 0,
  className,
}: {
  children: ReactNode;
  delay?: number;
  className?: string;
}) {
  const reduce = useReducedMotion();
  return (
    <motion.div
      className={className}
      initial={reduce ? false : { opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.2 }}
      transition={{ duration: 0.5, delay, ease: [0.16, 1, 0.3, 1] }}
    >
      {children}
    </motion.div>
  );
}

export function Stat({
  label,
  value,
  hint,
  emphasize,
}: {
  label: string;
  value: ReactNode;
  hint?: string;
  emphasize?: boolean;
}) {
  return (
    <div
      className="glass p-4 overflow-hidden"
      style={
        emphasize
          ? { borderColor: "rgba(79,142,247,0.4)" }
          : undefined
      }
    >
      {emphasize && (
        <div
          className="pointer-events-none absolute -right-6 -top-8 h-20 w-20 rounded-full blur-2xl"
          style={{ background: "rgba(79,142,247,0.16)" }}
        />
      )}
      <div className="text-[11px] uppercase tracking-[0.14em] text-[var(--fg-dim)]">
        {label}
      </div>
      <div
        className="text-2xl font-semibold mt-1.5 mono"
        style={{ color: emphasize ? "var(--lime)" : "var(--fg)" }}
      >
        {value}
      </div>
      {hint && <div className="text-xs text-[var(--fg-muted)] mt-1">{hint}</div>}
    </div>
  );
}
