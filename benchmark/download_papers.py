"""
Download all benchmark PDFs listed in papers.json.

Usage:
    python benchmark/download_papers.py              # download all
    python benchmark/download_papers.py --id P001   # download one
    python benchmark/download_papers.py --limit 5   # download first 5
    python benchmark/download_papers.py --retry      # only retry previously failed ones

PDFs are saved to: benchmark/data/pdfs/<ID>.pdf
Already-downloaded files are skipped automatically.
OpenReview URLs are retried with exponential backoff.
"""

import argparse
import json
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("ERROR: requests not installed. Run: pip install requests")
    sys.exit(1)

BENCHMARK_DIR = Path(__file__).parent
PAPERS_JSON   = BENCHMARK_DIR / "papers.json"
PDF_DIR       = BENCHMARK_DIR / "data" / "pdfs"
PDF_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def download_pdf(paper, max_retries=4):
    """Download a single paper PDF. Returns status string.
    Retries on 429 with exponential backoff (5s, 15s, 30s, 60s).
    """
    pid      = paper["id"]
    url      = paper["pdf_url"]
    out_path = PDF_DIR / (pid + ".pdf")

    if out_path.exists() and out_path.stat().st_size > 10_000:
        return "already_exists"

    is_openreview = "openreview.net" in url

    for attempt in range(max_retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=90, stream=True)

            if resp.status_code == 429:
                wait = [5, 15, 30, 60][min(attempt, 3)]
                print("  [429 rate-limit, waiting %ds...]" % wait, end="", flush=True)
                time.sleep(wait)
                continue

            resp.raise_for_status()

            content_type = resp.headers.get("content-type", "")
            # Stream to file
            out_path.write_bytes(b"")  # create/truncate
            with open(out_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=16384):
                    f.write(chunk)

            size_kb = out_path.stat().st_size // 1024
            if size_kb < 10:
                out_path.unlink(missing_ok=True)
                return "error: file too small (%d KB) -- likely HTML error page" % size_kb

            return "ok (%d KB)" % size_kb

        except requests.exceptions.HTTPError as e:
            if attempt < max_retries - 1:
                wait = [5, 15, 30, 60][min(attempt, 3)]
                print("  [HTTP %s, retrying in %ds...]" % (e.response.status_code, wait),
                      end="", flush=True)
                time.sleep(wait)
            else:
                return "error: %s" % e

        except Exception as e:
            return "error: %s" % e

    return "error: max retries exceeded"


def main():
    parser = argparse.ArgumentParser(description="Download benchmark PDFs")
    parser.add_argument("--id",    type=str,  help="Download one paper by ID")
    parser.add_argument("--limit", type=int,  help="Download first N papers only")
    parser.add_argument("--retry", action="store_true",
                        help="Only retry papers whose PDFs are missing (skip already-downloaded)")
    args = parser.parse_args()

    with open(PAPERS_JSON) as f:
        papers = json.load(f)

    if args.id:
        papers = [p for p in papers if p["id"] == args.id]
        if not papers:
            print("ERROR: Paper ID '%s' not found." % args.id)
            sys.exit(1)
    elif args.limit:
        papers = papers[: args.limit]

    if args.retry:
        # only papers whose PDF is missing or tiny
        papers = [
            p for p in papers
            if not (PDF_DIR / (p["id"] + ".pdf")).exists()
            or (PDF_DIR / (p["id"] + ".pdf")).stat().st_size < 10_000
        ]
        print("Retrying %d missing/failed papers..." % len(papers))

    total   = len(papers)
    ok      = 0
    skipped = 0
    failed  = []

    print("\nDownloading %d PDFs -> %s\n" % (total, PDF_DIR))

    for idx, paper in enumerate(papers, 1):
        pid   = paper["id"]
        title = paper["title"][:60]
        print("[%02d/%d]  %s  %s" % (idx, total, pid, title), end=" ... ", flush=True)

        # OpenReview: be extra polite — wait 3s between requests
        if "openreview.net" in paper["pdf_url"] and idx > 1:
            time.sleep(3)

        status = download_pdf(paper)
        print(status)

        if status == "already_exists":
            skipped += 1
        elif status.startswith("ok"):
            ok += 1
            time.sleep(0.5)
        else:
            failed.append((pid, paper["pdf_url"], status))

    print("\n" + "=" * 55)
    print("  Done: %d downloaded  |  %d skipped  |  %d failed" % (ok, skipped, len(failed)))
    if failed:
        print("\n  Failed downloads:")
        for pid, url, reason in failed:
            print("    %s: %s" % (pid, url))
            print("         %s" % reason)
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
