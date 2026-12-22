#!/usr/bin/env python3
"""Build a repo-wide token-ID suffix-lookup corpus for Lamina NemoChonk (--spec-corpus / LAMINA_SPEC_CORPUS).

Uses the running server's POST /tokenize endpoint so token IDs match the loaded model exactly.
Separates files with -1 boundary sentinels so lookup drafts never bleed across unrelated files.
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

SKIP_DIRS = {
    ".git", "build", "node_modules", ".next", "dist", "target", "__pycache__",
    ".venv", "venv", ".pytest_cache", "cudacache", "third_party",
}
DEFAULT_EXTS = {
    ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".py", ".ts", ".tsx",
    ".js", ".jsx", ".rs", ".go", ".md", ".cmake", ".toml", ".json", ".sh", ".yaml", ".yml",
}


def tokenize(url: str, text: str) -> list[int]:
    req = urllib.request.Request(
        url.rstrip("/") + "/tokenize",
        data=json.dumps({"content": text, "add_special": False}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return data["tokens"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", help="Repository directory to index")
    ap.add_argument("-o", "--out", required=True, help="Output token-ID file path")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Lamina server base URL")
    ap.add_argument("--max-file-bytes", type=int, default=200_000, help="Skip files larger than this")
    ap.add_argument("--max-tokens", type=int, default=2_000_000, help="Stop after indexing this many tokens")
    ap.add_argument("--exts", default=",".join(sorted(DEFAULT_EXTS)), help="Comma-separated extensions")
    args = ap.parse_args()

    exts = {e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower()
            for e in args.exts.split(",") if e.strip()}
    root = Path(args.root).resolve()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    files = 0
    total = 0
    with out.open("w", encoding="utf-8") as f:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
            for name in sorted(filenames):
                p = Path(dirpath) / name
                if p.suffix.lower() not in exts:
                    continue
                try:
                    st = p.stat()
                    if st.st_size == 0 or st.st_size > args.max_file_bytes:
                        continue
                    text = p.read_text(encoding="utf-8", errors="ignore")
                    if not text.strip():
                        continue
                    toks = tokenize(args.url, text)
                except Exception as exc:
                    print(f"skip {p}: {exc}", file=sys.stderr)
                    continue
                if len(toks) < 8:
                    continue
                if files > 0:
                    f.write("-1\n")
                f.write(" ".join(str(t) for t in toks))
                f.write("\n")
                files += 1
                total += len(toks)
                if total >= args.max_tokens:
                    break
            if total >= args.max_tokens:
                break

    est_mib = (total * 8 + (1 << (total * 2 - 1).bit_length()) * 16) / (1024 * 1024) if total else 0.0
    print(f"Wrote {out}: {files} files, {total:,} tokens (~{est_mib:.1f} MiB RAM in SuffixDrafter)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
