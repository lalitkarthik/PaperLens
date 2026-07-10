"use client";

import { use, useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { motion } from "motion/react";
import { api } from "@/lib/api";
import type { RunStatus, Trace } from "@/lib/types";
import { isTerminal } from "@/lib/types";
import { StatusBadge, Stat, Reveal, Spinner, TrashIcon } from "@/components/ui";
import { Traces } from "@/components/Traces";
import { Processing } from "@/components/Processing";

export default function RunPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = use(params);
  const router = useRouter();
  const [run, setRun] = useState<RunStatus | null>(null);
  const [traces, setTraces] = useState<Trace[] | null>(null);
  const [notFound, setNotFound] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  async function remove() {
    setDeleting(true);
    try {
      if (timer.current) clearInterval(timer.current);
      await api.deleteRun(id);
      router.push("/");
    } catch {
      setDeleting(false);
    }
  }

  const load = useCallback(async () => {
    try {
      const r = await api.getRun(id);
      setRun(r);
      if (isTerminal(r.status)) {
        if (timer.current) clearInterval(timer.current);
        if (r.status === "done") {
          api.getTraces(id).then(setTraces).catch(() => setTraces([]));
        }
      } else if (r.status === "reviewing") {
        // Traces are written as the reviewers query retrieval — poll them live so
        // the processing view shows real activity instead of a bare spinner.
        api.getTraces(id).then(setTraces).catch(() => {});
      }
    } catch {
      setNotFound(true);
      if (timer.current) clearInterval(timer.current);
    }
  }, [id]);

  useEffect(() => {
    // Initial fetch for a polling subscription: setState happens after the network
    // await inside load (in a callback), not synchronously — safe to poll.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    load();
    timer.current = setInterval(load, 3000);
    return () => {
      if (timer.current) clearInterval(timer.current);
    };
  }, [load]);

  if (notFound)
    return (
      <div className="glass p-8 text-center">
        <p className="text-[var(--fg-muted)]">Run not found.</p>
        <Link href="/" className="btn btn-ghost mt-4 inline-flex">
          Back to runs
        </Link>
      </div>
    );

  if (!run)
    return (
      <div className="flex items-center gap-3 text-[var(--fg-muted)]">
        <Spinner /> Loading run
      </div>
    );

  const processing = !isTerminal(run.status);
  const done = run.status === "done";
  const failed = run.status === "failed";

  return (
    <div className="grid gap-8">
      {/* Header */}
      <div className="flex items-start justify-between gap-4 flex-wrap">
        <div>
          <Link
            href="/"
            className="text-xs text-[var(--fg-dim)] hover:text-[var(--lime)] transition-colors"
          >
            ‹ All runs
          </Link>
          <h1 className="text-2xl md:text-3xl font-semibold tracking-tight mt-1">
            Review
          </h1>
          <div className="text-xs text-[var(--fg-dim)] mono mt-1">{id}</div>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge status={run.status} />
          <button
            aria-label="Delete run"
            title="Delete run"
            onClick={remove}
            disabled={deleting}
            className="grid place-items-center w-9 h-9 rounded-lg border border-[var(--glass-border)] text-[var(--fg-dim)] transition hover:border-[color:var(--red)] hover:text-[color:var(--red)] disabled:opacity-40"
          >
            {deleting ? <Spinner /> : <TrashIcon />}
          </button>
        </div>
      </div>

      {/* Processing */}
      {processing && <Processing status={run.status} traces={traces} />}

      {/* Failed */}
      {failed && (
        <div
          className="glass p-6"
          style={{ borderColor: "rgba(239,68,68,0.3)" }}
        >
          <div className="font-medium" style={{ color: "var(--red)" }}>
            Review failed
          </div>
          <div className="text-sm text-[var(--fg-muted)] mono mt-2 whitespace-pre-wrap">
            {run.error || "Unknown error."}
          </div>
        </div>
      )}

      {/* Done: dashboard */}
      {done && (
        <>
          <Reveal>
            <div className="grid gap-3">
              {/* Verdict — prose, not a number, so it gets its own card */}
              <div
                className="glass p-5 relative overflow-hidden"
                style={{ borderColor: "rgba(79,142,247,0.35)" }}
              >
                <div
                  className="pointer-events-none absolute -right-10 -top-10 h-32 w-32 rounded-full blur-3xl"
                  style={{ background: "rgba(79,142,247,0.1)" }}
                />
                <div className="text-[11px] uppercase tracking-[0.14em] text-[var(--fg-dim)]">
                  Publishability verdict
                </div>
                <p className="text-lg md:text-xl font-medium leading-snug mt-2 max-w-[70ch]">
                  {run.publishability ?? "No verdict returned."}
                </p>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <Stat
                  label="Fact score"
                  value={
                    run.fact_score != null ? run.fact_score.toFixed(2) : "—"
                  }
                  hint={
                    run.factual == null
                      ? undefined
                      : run.factual
                        ? "claims supported"
                        : "issues found"
                  }
                  emphasize
                />
                <Stat
                  label="QA tokens"
                  value={
                    run.qa_tokens != null
                      ? run.qa_tokens.toLocaleString()
                      : "—"
                  }
                />
              </div>
            </div>
          </Reveal>

          {run.suggestions && (
            <Reveal delay={0.05}>
              <section className="grid gap-3">
                <h2 className="text-lg font-semibold tracking-tight">
                  Reviewer suggestions
                </h2>
                <div className="glass p-5 text-sm leading-relaxed text-[var(--fg-muted)] whitespace-pre-wrap">
                  {run.suggestions}
                </div>
              </section>
            </Reveal>
          )}

          <Reveal delay={0.15}>
            <section className="grid gap-3">
              <div className="flex items-center justify-between">
                <h2 className="text-lg font-semibold tracking-tight">
                  Retrieval traces
                </h2>
                {traces && (
                  <span className="text-xs text-[var(--fg-dim)] mono">
                    {traces.length} queries
                  </span>
                )}
              </div>
              {traces === null ? (
                <div className="flex items-center gap-2 text-sm text-[var(--fg-muted)]">
                  <Spinner /> Loading traces
                </div>
              ) : (
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={{ duration: 0.4 }}
                >
                  <Traces traces={traces} />
                </motion.div>
              )}
            </section>
          </Reveal>
        </>
      )}
    </div>
  );
}
