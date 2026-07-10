"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import { motion, useReducedMotion } from "motion/react";
import { api } from "@/lib/api";
import type { RunListItem } from "@/lib/types";
import { StatusBadge, Spinner, TrashIcon } from "@/components/ui";

export default function Home() {
  const router = useRouter();
  const reduce = useReducedMotion();
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [topic, setTopic] = useState("Machine Learning");
  const [reviewers, setReviewers] = useState(1);
  const [submitting, setSubmitting] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunListItem[] | null>(null);
  const [health, setHealth] = useState<string>("");
  const inputRef = useRef<HTMLInputElement>(null);

  const [deleting, setDeleting] = useState<Set<string>>(new Set());

  const loadRuns = useCallback(async () => {
    try {
      setRuns(await api.listRuns(20));
    } catch {
      setRuns([]);
    }
  }, []);

  async function removeRun(e: React.MouseEvent, id: string) {
    e.preventDefault();
    e.stopPropagation();
    setDeleting((s) => new Set(s).add(id));
    try {
      await api.deleteRun(id);
      setRuns((rs) => (rs ? rs.filter((r) => r.id !== id) : rs));
    } catch {
      setDeleting((s) => {
        const n = new Set(s);
        n.delete(id);
        return n;
      });
    }
  }

  useEffect(() => {
    api
      .health()
      .then((h) =>
        setHealth(
          h.status === "ok"
            ? "ok"
            : `degraded: missing ${h.missing_env.join(", ")}`,
        ),
      )
      .catch(() => setHealth("offline"));
    // Initial fetch for a polling subscription: setState happens after the network
    // await inside loadRuns (in a callback), not synchronously — safe to poll.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    loadRuns();
    const t = setInterval(loadRuns, 5000);
    return () => clearInterval(t);
  }, [loadRuns]);

  function pickFile(f: File | null) {
    setFile(f);
    if (f && !title) setTitle(f.name.replace(/\.pdf$/i, ""));
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setSubmitting(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("title", title || file.name);
      form.append("topic", topic);
      form.append("reviewers", String(reviewers));
      const { run_id } = await api.analyze(form);
      router.push(`/runs/${run_id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
      setSubmitting(false);
    }
  }

  return (
    <div className="grid gap-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]">
      {/* Upload */}
      <section className="min-w-0">
        <h1 className="text-3xl md:text-4xl font-semibold tracking-tight leading-[1.05]">
          Review a paper with{" "}
          <span style={{ color: "var(--lime)" }}>retrieval you can trace</span>
        </h1>
        <p className="text-[var(--fg-muted)] mt-3 mb-6 text-sm max-w-[52ch] leading-relaxed">
          Upload a PDF. PaperLens ingests it into pgvector, runs multi-reviewer
          critique over hybrid retrieval, fact-checks the claims, and shows every
          retrieval it used.
        </p>

        <form onSubmit={submit} className="glass p-5 grid gap-4">
          <div
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              pickFile(e.dataTransfer.files?.[0] ?? null);
            }}
            className="rounded-2xl p-7 text-center cursor-pointer transition-colors"
            style={{
              border: "1px dashed",
              borderColor: dragging
                ? "var(--lime)"
                : "var(--glass-border)",
              background: dragging ? "rgba(79,142,247,0.07)" : "transparent",
            }}
          >
            <input
              ref={inputRef}
              type="file"
              accept="application/pdf"
              className="hidden"
              onChange={(e) => pickFile(e.target.files?.[0] ?? null)}
            />
            {file ? (
              <div className="font-medium flex items-center justify-center gap-2">
                <span
                  className="inline-block w-2 h-2 rounded-full"
                  style={{ background: "var(--lime)" }}
                />
                {file.name}
              </div>
            ) : (
              <div className="text-[var(--fg-muted)] text-sm">
                Drop a PDF here or{" "}
                <span style={{ color: "var(--lime)" }}>browse</span>
                <div className="text-[var(--fg-dim)] text-xs mt-1">
                  max 25 MB
                </div>
              </div>
            )}
          </div>

          <label className="grid gap-1.5 text-sm">
            <span className="text-[var(--fg-muted)]">Title</span>
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Paper title"
              required
            />
          </label>

          <div className="grid grid-cols-2 gap-4">
            <label className="grid gap-1.5 text-sm">
              <span className="text-[var(--fg-muted)]">Topic</span>
              <input value={topic} onChange={(e) => setTopic(e.target.value)} />
            </label>
            <label className="grid gap-1.5 text-sm">
              <span className="text-[var(--fg-muted)]">Reviewers</span>
              <select
                value={reviewers}
                onChange={(e) => setReviewers(Number(e.target.value))}
              >
                {[1, 2, 3, 4].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {error && (
            <div
              className="text-sm rounded-lg px-3 py-2"
              style={{
                color: "var(--red)",
                background: "rgba(239,68,68,0.08)",
                border: "1px solid rgba(239,68,68,0.22)",
              }}
            >
              {error}
            </div>
          )}

          <button
            className="btn btn-primary"
            disabled={!file || submitting}
            type="submit"
          >
            {submitting ? (
              <>
                <Spinner /> Starting review
              </>
            ) : (
              "Analyze paper"
            )}
          </button>
        </form>

        <div className="mt-3 text-xs text-[var(--fg-dim)] flex items-center gap-2">
          <span
            className="dot"
            style={{
              background: health === "ok" ? "var(--lime)" : "var(--red)",
              boxShadow:
                health === "ok" ? "0 0 8px var(--lime)" : "0 0 8px var(--red)",
            }}
          />
          API {health || "connecting"}
        </div>
      </section>

      {/* Recent runs */}
      <section className="min-w-0">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-lg font-semibold tracking-tight">Recent runs</h2>
          {runs === null && <Spinner />}
        </div>
        <div className="grid gap-2.5">
          {runs?.length === 0 && (
            <div className="glass p-8 text-center text-[var(--fg-muted)] text-sm">
              No runs yet. Upload a paper to get started.
            </div>
          )}
          {runs?.map((r, i) => (
            <motion.div
              key={r.id}
              className="min-w-0"
              initial={reduce ? false : { opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{
                duration: 0.4,
                delay: Math.min(i * 0.04, 0.3),
                ease: [0.16, 1, 0.3, 1],
              }}
              whileHover={reduce ? undefined : { y: -2 }}
            >
              <Link
                href={`/runs/${r.id}`}
                className="group glass p-4 flex items-center justify-between gap-3 transition-colors hover:border-[color:var(--lime)]"
                style={{ display: "flex" }}
              >
                <div className="min-w-0">
                  <div className="font-medium truncate">
                    {r.papers?.title || r.papers?.filename || "Untitled paper"}
                  </div>
                  <div className="text-xs text-[var(--fg-dim)] mono mt-1 truncate">
                    {r.id.slice(0, 8)}
                    {r.elapsed_s != null && ` · ${r.elapsed_s}s`}
                    {r.publishability && ` · ${r.publishability}`}
                  </div>
                </div>
                <div className="flex items-center gap-2 flex-none">
                  <StatusBadge status={r.status} />
                  <button
                    aria-label="Delete run"
                    title="Delete run"
                    onClick={(e) => removeRun(e, r.id)}
                    disabled={deleting.has(r.id)}
                    className="grid place-items-center w-8 h-8 rounded-lg border border-transparent text-[var(--fg-dim)] opacity-0 group-hover:opacity-100 focus:opacity-100 transition hover:border-[color:var(--red)] hover:text-[color:var(--red)] disabled:opacity-40"
                  >
                    {deleting.has(r.id) ? <Spinner /> : <TrashIcon />}
                  </button>
                </div>
              </Link>
            </motion.div>
          ))}
        </div>
      </section>
    </div>
  );
}
