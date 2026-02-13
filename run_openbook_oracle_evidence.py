"""
Generate or postprocess TANQ "prediction_table" outputs using OpenAI-compatible
/v1/chat/completions (works with vLLM OpenAI server).

Key goal: produce tables that are parseable by TANQ's tanq_utils._parse_table:
- rows are split by EXACT " | " (space-pipe-space)
- no requirement for markdown separator row
- optional first line "title | ..."
"""

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import requests


def author_headers_len(text: str) -> int:
    lines = (text or "").lower().splitlines()
    if not lines:
        return 0
    offset = 1 if lines[0].startswith("title |") else 0
    rows = []
    for line in lines[offset:]:
        rows.append(tuple(v.strip() for v in line.split(" | ")))
    return len(rows[0]) if rows else 0


def is_author_parseable_table(text: str) -> bool:
    return author_headers_len(text) >= 2


# 
# Table extraction + normalization
_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*([\s\S]*?)```", re.M)

# classic markdown separator row like: | --- | --- |
_SEP_ROW_RE = re.compile(r'^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$')

def strip_code_fences(s: str) -> str:
    if not s:
        return s
    m = _CODE_FENCE_RE.search(s)
    if m:
        return m.group(1).strip()
    return s.strip()


def normalize_to_author_table(raw: str) -> str:
    """
    Take arbitrary model text, extract the best table-looking block,
    and normalize it into author-parseable format:
      - remove code fences
      - keep only contiguous lines containing pipes
      - remove markdown separator row if present
      - remove leading/trailing pipes
      - join cells with exact " | "
      - enforce consistent column count by padding with ""
    """
    if not raw:
        return ""

    text = strip_code_fences(raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Split + keep non-empty
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return ""

    # Find contiguous blocks that look like table rows (contain '|')
    cand_blocks: List[List[str]] = []
    cur: List[str] = []
    for ln in lines:
        if "|" in ln:
            cur.append(ln)
        else:
            if cur:
                cand_blocks.append(cur)
                cur = []
    if cur:
        cand_blocks.append(cur)

    if not cand_blocks:
        return ""

    # Score blocks: prefer many lines, and many " | " occurrences
    def score(block: List[str]) -> Tuple[int, int]:
        return (len(block), sum(ln.count("|") for ln in block))

    best = max(cand_blocks, key=score)

    # Remove markdown separator row(s) if present
    best2 = [ln for ln in best if not _SEP_ROW_RE.match(ln)]

    # Convert each line: split by '|' (any spacing), strip, drop empty edges
    rows: List[List[str]] = []
    for ln in best2:
        parts = [p.strip() for p in ln.split("|")]
        if parts and parts[0] == "":
            parts = parts[1:]
        if parts and parts[-1] == "":
            parts = parts[:-1]
        # If it doesn't actually have 2+ cells, skip
        if len(parts) >= 2:
            rows.append(parts)

    if not rows:
        return ""

    # Optional: if model put "Title: ..." line, convert to "title | ..."
    # We only do this if first row is a single cell style (not possible here) so skip.

    # Enforce consistent column count by padding
    max_cols = max(len(r) for r in rows)
    for r in rows:
        if len(r) < max_cols:
            r.extend([""] * (max_cols - len(r)))

    # Re-join with EXACT " | "
    out_lines = [" | ".join(r) for r in rows]
    return "\n".join(out_lines).strip()


# -----------------------------
# vLLM OpenAI-compatible client
# -----------------------------
def _normalize_base_url(base_url: str) -> str:
    """
    Accept:
      http://127.0.0.1:8000
      http://127.0.0.1:8000/v1
    Return:
      http://127.0.0.1:8000/v1
    """
    b = (base_url or "").strip().rstrip("/")
    if not b:
        raise ValueError("base_url is empty")
    if not b.endswith("/v1"):
        b = b + "/v1"
    return b


def openai_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout_s: int,
    retries: int,
) -> str:
    url = _normalize_base_url(base_url) + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = e
            # backoff
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"OpenAI call failed after retries: {last_err}") from last_err


# -----------------------------
# Prompting
# -----------------------------
def build_prompt(question: str, evidence: str) -> List[Dict[str, str]]:
    # IMPORTANT: Do NOT ask for markdown separator line.
    sys_msg = (
        "You are a table generator. Return ONLY a table with rows separated by newlines.\n"
        "Formatting rules (STRICT):\n"
        "1) Each row MUST use exact separator: space-pipe-space  (\" a | b | c \")\n"
        "2) Do NOT use leading or trailing pipes.\n"
        "3) Do NOT include a markdown separator row like ---|---.\n"
        "4) No extra text, no bullets, no explanations, no code fences.\n"
        "5) The first row must be headers. Use at least 2 columns.\n"
    )
    user_msg = (
        "Question:\n"
        f"{question}\n\n"
        "Oracle evidence:\n"
        f"{evidence}\n\n"
        "Return only the answer table."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


# IO help
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def cmd_postprocess(args: argparse.Namespace) -> None:
    data = read_jsonl(args.input)
    total = len(data)
    kept = 0
    parseable = 0

    for ex in data:
        raw = ex.get(args.source_key, "")
        norm = normalize_to_author_table(raw)
        ex[args.pred_key] = norm
        kept += 1
        if is_author_parseable_table(norm):
            parseable += 1

    write_jsonl(args.output, data)
    print(f"total: {total}")
    print(f"wrote: {kept}")
    print(f"author_parseable: {parseable}")
    print(f"OUT: {args.output}")


def cmd_generate(args: argparse.Namespace) -> None:
    data = read_jsonl(args.input)
    total = len(data)

    out_rows: List[Dict[str, Any]] = []
    # resume: if output exists, continue after existing lines
    done = 0
    if os.path.exists(args.output) and not args.overwrite:
        with open(args.output, "r", encoding="utf-8") as f:
            for _ in f:
                done += 1
        if done > 0:
            # load existing to preserve
            out_rows = read_jsonl(args.output)
            print(f"[resume] found {done} existing rows in {args.output}")

    author_ok = 0
    failed = 0

    for idx, ex in enumerate(data, start=1):
        if idx <= done:
            # count existing parseable
            t = out_rows[idx - 1].get(args.pred_key, "")
            if is_author_parseable_table(t):
                author_ok += 1
            continue

        q = ex.get(args.question_key, "")
        ev = ex.get(args.evidence_key, "")
        msgs = build_prompt(q, ev)

        try:
            raw = openai_chat_completion(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                messages=msgs,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout_s,
                retries=args.retries,
            )
            norm = normalize_to_author_table(raw)

            # If still not parseable, do ONE strict retry prompt
            if not is_author_parseable_table(norm):
                retry_msgs = [
                    {"role": "system", "content": build_prompt("", "")[0]["content"]},
                    {"role": "user", "content": (
                        "Fix formatting ONLY. Return the same table content, but obey STRICT rules.\n"
                        "Your last output:\n"
                        f"{strip_code_fences(raw)}"
                    )},
                ]
                raw2 = openai_chat_completion(
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=args.model,
                    messages=retry_msgs,
                    temperature=0.0,
                    max_tokens=args.max_tokens,
                    timeout_s=args.timeout_s,
                    retries=args.retries,
                )
                norm2 = normalize_to_author_table(raw2)
                if is_author_parseable_table(norm2):
                    norm = norm2

            new_ex = dict(ex)
            new_ex[args.pred_key] = norm
            out_rows.append(new_ex)

            if is_author_parseable_table(norm):
                author_ok += 1
            else:
                failed += 1

        except Exception as e:
            failed += 1
            new_ex = dict(ex)
            new_ex[args.pred_key] = ""
            new_ex["_openbook_oracle_debug"] = {"error": str(e)[:500]}
            out_rows.append(new_ex)

        # stream-write every N rows to avoid losing progress
        if idx % args.flush_every == 0 or idx == total:
            write_jsonl(args.output, out_rows)

        if idx % 25 == 0 or idx == total:
            print(f"[{idx}/{total}] author_parseable={author_ok} failed={failed}", flush=True)

    write_jsonl(args.output, out_rows)
    print(f"DONE: {args.output}")
    print(f"author_parseable={author_ok}/{total}  failed={failed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["postprocess", "generate"], required=True)
    ap.add_argument("--input", required=True, help="Input JSONL")
    ap.add_argument("--output", required=True, help="Output JSONL")

    # keys
    ap.add_argument("--source_key", default="result_openbook_oracle_evidence",
                    help="(postprocess) key to extract raw model text from")
    ap.add_argument("--pred_key", default="prediction_table",
                    help="Key to write normalized/pred table into")

    ap.add_argument("--question_key", default="ext_question_rephrased")
    ap.add_argument("--evidence_key", default="result_openbook_oracle_evidence")

    # model/server
    ap.add_argument("--model", default=None)
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api_key", default="EMPTY")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--timeout_s", type=int, default=120)
    ap.add_argument("--retries", type=int, default=3)

    # runtime
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--flush_every", type=int, default=10)

    args = ap.parse_args()

    if args.mode == "generate":
        if not args.model:
            raise SystemExit("--model is required in generate mode")
        if args.overwrite and os.path.exists(args.output):
            os.remove(args.output)
        cmd_generate(args)
    else:
        cmd_postprocess(args)


if __name__ == "__main__":
    main()

