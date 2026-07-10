# -*- coding: utf-8 -*-
"""
PaperLens Simple Benchmark
===========================
1. Load papers.json (45 papers: 28 accept, 17 reject)
2. For each paper: run the full PaperLens pipeline
3. Compare publishability output vs ground truth label
4. Report: robustness rate + accuracy

Usage:
    python benchmark/run_benchmark.py
    python benchmark/run_benchmark.py --limit 5          # test first 5 only
    python benchmark/run_benchmark.py --id P001          # test one paper
    python benchmark/run_benchmark.py --resume           # skip already-done papers
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

# -- ensure paperlens is importable --
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

from paperlens.app.core.pipeline import create_paperlens_pipeline
from paperlens.app.core.schemas import Paper
from paperlens.app.core.states import FactCheckerState, PaperState, QuestionState, TokenTracker

# -- paths --
BENCHMARK_DIR = Path(__file__).parent
PAPERS_JSON   = BENCHMARK_DIR / "papers.json"
PDF_DIR       = BENCHMARK_DIR / "data" / "pdfs"
RESULTS_FILE  = BENCHMARK_DIR / "results.json"

PDF_DIR.mkdir(parents=True, exist_ok=True)


# -- label normalisation --
ACCEPT_KEYWORDS = [
    "strong accept", "accept", "publishable", "ready for publication",
    "borderline accept", "oral", "spotlight", "poster"
]
REJECT_KEYWORDS = [
    "strong reject", "weak reject", "borderline reject",
    "major revision", "needs major revision",
    "not publishable", "not recommended", "reject"
]

def normalise_label(publishability_text):
    """Return 'accept' or 'reject' from free-text publishability output."""
    if publishability_text is None:
        return "unknown"
    text = publishability_text.lower()
    for kw in ACCEPT_KEYWORDS:
        if kw in text:
            return "accept"
    for kw in REJECT_KEYWORDS:
        if kw in text:
            return "reject"
    return "unknown"


# -- pipeline runner --
def run_paper(pdf_path, title, topic):
    """Run PaperLens on one paper. Returns result dict."""
    paper = Paper(
        filepath=str(pdf_path),
        title=title,
        topic=topic,
        filename=pdf_path.name,
        sections=["Abstract", "Introduction", "Methodology", "Results", "Conclusion"],
    )
    qa_input = QuestionState(
        messages=[],
        paper=paper,
        num_reviewers=1,   # keep it fast: 1 reviewer for benchmark
        token_usage=TokenTracker(),
        reviewers=[],
        queries=[],
    )
    initial_state = PaperState(
        qa_results=qa_input,
        fact_checker_results=FactCheckerState(paper=paper),
    )

    graph = create_paperlens_pipeline()
    t0 = time.perf_counter()
    final_state_raw = graph.invoke(initial_state, {"recursion_limit": 1000})
    elapsed = time.perf_counter() - t0

    final = PaperState(**final_state_raw)
    return {
        "publishability": final.overall_assessment.publishability,
        "fact_score":     final.overall_assessment.fact_checker_score,
        "is_factual":     final.overall_assessment.factual,
        "suggestions":    final.overall_assessment.suggestions,
        "latency_s":      round(elapsed, 1),
        "qa_tokens":      final.qa_results.token_usage.net_tokens,
    }


# -- save results --
def save(results):
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)


# -- main benchmark loop --
def run_benchmark(papers, resume=False):

    # load existing results if resuming
    existing = {}
    if resume and RESULTS_FILE.exists():
        with open(RESULTS_FILE) as f:
            for row in json.load(f):
                existing[row["id"]] = row
        print("[RESUME] Found %d already-done papers. Skipping them." % len(existing))

    all_results = list(existing.values())
    n_total     = len(papers)

    print("")
    print("=" * 60)
    print("  PaperLens Benchmark  --  %d papers" % n_total)
    print("=" * 60)
    print("")

    for idx, paper in enumerate(papers, 1):
        pid   = paper["id"]
        title = paper["title"]
        label = paper["decision"]   # ground truth
        url   = paper["pdf_url"]
        topic = paper.get("topic", "Machine Learning")

        if resume and pid in existing:
            print("[%02d/%d] SKIP  %s -- %s" % (idx, n_total, pid, title[:55]))
            continue

        pdf_path = PDF_DIR / (pid + ".pdf")

        # -- check PDF exists --
        if not pdf_path.exists():
            print("[%02d/%d] MISSING PDF  %s" % (idx, n_total, pid))
            print("         Download from: %s" % url)
            print("")
            result = {
                "id": pid, "title": title, "ground_truth": label,
                "status": "missing_pdf", "predicted": None,
                "correct": None, "latency_s": None, "fact_score": None,
                "publishability_raw": None, "url": url,
            }
            all_results.append(result)
            save(all_results)
            continue

        # -- run pipeline --
        print("[%02d/%d] RUNNING  %s -- %s" % (idx, n_total, pid, title[:55]),
              end="", flush=True)
        try:
            out       = run_paper(pdf_path, title, topic)
            predicted = normalise_label(out["publishability"])
            correct   = (predicted == label) if predicted != "unknown" else None

            result = {
                "id":                pid,
                "title":             title,
                "ground_truth":      label,
                "status":            "success",
                "predicted":         predicted,
                "publishability_raw": out["publishability"],
                "correct":           correct,
                "latency_s":         out["latency_s"],
                "fact_score":        out["fact_score"],
                "is_factual":        out["is_factual"],
                "url":               url,
            }
            if correct is True:
                mark = "[OK]"
            elif correct is None:
                mark = "[??]"
            else:
                mark = "[WRONG]"

            print("  %s  predicted=%s  gt=%s  %.1fs"
                  % (mark, predicted, label, out["latency_s"]))

        except Exception as e:
            print("  [ERROR]  %s" % e)
            traceback.print_exc()
            result = {
                "id": pid, "title": title, "ground_truth": label,
                "status": "error", "predicted": None, "correct": None,
                "latency_s": None, "fact_score": None,
                "publishability_raw": None, "error": str(e), "url": url,
            }

        all_results.append(result)
        save(all_results)

    print_summary(all_results)


# -- print summary --
def print_summary(results):
    total     = len(results)
    missing   = sum(1 for r in results if r["status"] == "missing_pdf")
    errors    = sum(1 for r in results if r["status"] == "error")
    success   = sum(1 for r in results if r["status"] == "success")
    evaluated = [r for r in results if r["status"] == "success"
                 and r["correct"] is not None]
    correct   = sum(1 for r in evaluated if r["correct"])
    unknown   = sum(1 for r in results if r["status"] == "success"
                    and r["correct"] is None)

    accept_results = [r for r in evaluated if r["ground_truth"] == "accept"]
    reject_results = [r for r in evaluated if r["ground_truth"] == "reject"]
    acc_correct    = sum(1 for r in accept_results if r["correct"])
    rej_correct    = sum(1 for r in reject_results if r["correct"])

    latencies = [r["latency_s"] for r in results if r["latency_s"] is not None]
    avg_lat   = round(sum(latencies) / len(latencies), 1) if latencies else None

    print("")
    print("=" * 60)
    print("  BENCHMARK SUMMARY")
    print("=" * 60)
    print("  Total papers:          %d" % total)
    print("  Missing PDFs:          %d  <- download from papers.json URLs" % missing)
    print("  Pipeline errors:       %d" % errors)
    print("  Successfully run:      %d" % success)
    print("  Unknown predictions:   %d  <- output not 'accept'/'reject'" % unknown)
    print("")
    print("  Robustness rate:       %d/%d = %s" % (success, total - missing, pct(success, total - missing)))
    print("  Overall accuracy:      %d/%d = %s" % (correct, len(evaluated), pct(correct, len(evaluated))))
    print("    Accept accuracy:     %d/%d = %s" % (acc_correct, len(accept_results), pct(acc_correct, len(accept_results))))
    print("    Reject accuracy:     %d/%d = %s" % (rej_correct, len(reject_results), pct(rej_correct, len(reject_results))))
    print("")
    if avg_lat:
        print("  Avg latency / paper:   %ss" % avg_lat)
    print("  Results saved to:      %s" % RESULTS_FILE)
    print("=" * 60)
    print("")

    # per-paper breakdown
    print("  Per-paper results:")
    print("  %-6s %-8s %-12s %-8s %s" % ("ID", "GT", "Predicted", "Result", "Latency"))
    print("  " + "-" * 50)
    for r in results:
        if r["correct"] is True:
            mark = "OK"
        elif r["correct"] is None:
            mark = "??"
        elif r["correct"] is False:
            mark = "WRONG"
        else:
            mark = r["status"]
        pred = r["predicted"] or r["status"]
        lat  = ("%ss" % r["latency_s"]) if r["latency_s"] else "---"
        print("  %-6s %-8s %-12s %-8s %s" % (r["id"], r["ground_truth"], pred, mark, lat))


def pct(num, den):
    if den == 0:
        return "N/A"
    return "%.1f%%" % (100.0 * num / den)


# -- CLI --
def main():
    parser = argparse.ArgumentParser(description="PaperLens benchmark runner")
    parser.add_argument("--limit",  type=int,  help="Run only the first N papers")
    parser.add_argument("--id",     type=str,  help="Run a single paper by ID (e.g. P001)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip papers already in results.json")
    args = parser.parse_args()

    with open(PAPERS_JSON) as f:
        papers = json.load(f)

    if args.id:
        papers = [p for p in papers if p["id"] == args.id]
        if not papers:
            print("ERROR: Paper ID '%s' not found in papers.json" % args.id)
            sys.exit(1)
    elif args.limit:
        papers = papers[: args.limit]

    run_benchmark(papers, resume=args.resume)


if __name__ == "__main__":
    main()
