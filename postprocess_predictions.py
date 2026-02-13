import argparse, json, re
from typing import List, Tuple, Optional

SEP_RE = re.compile(r'^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$')

def normalize_line_to_author_pipe(line: str) -> Optional[str]:
    """
    Convert markdown-ish row (with or without outer pipes / weird spacing)
    into author's expected format: "a | b | c"
    Return None for non-row lines.
    """
    if line is None:
        return None
    ln = line.strip()
    if not ln:
        return None

    # drop code fences
    if ln.startswith("```"):
        return None

    # must have at least one pipe
    if "|" not in ln:
        return None

    # split on | and strip each cell
    parts = [p.strip() for p in ln.split("|")]

    # remove empty edges if line begins/ends with |
    if parts and parts[0] == "":
        parts = parts[1:]
    if parts and parts[-1] == "":
        parts = parts[:-1]

    # if still too small, not a table row
    if len(parts) < 2:
        return None

    # remove obvious separator-only rows like: | --- | --- |
    # but we do this check using the original line too
    if SEP_RE.match(ln):
        return None

    return " | ".join(parts)

def extract_best_table_block(text: str) -> str:
    """
    Extract the best contiguous block of rows that can be parsed by the author parser.
    We:
      - normalize rows to " | "
      - drop separator rows
      - choose the longest contiguous block of normalized rows
    """
    if not text:
        return ""

    # normalize newlines
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    norm_rows: List[Optional[str]] = [normalize_line_to_author_pipe(ln) for ln in raw_lines]

    # find contiguous blocks of non-None rows
    blocks: List[List[str]] = []
    cur: List[str] = []
    for r in norm_rows:
        if r is None:
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(r)
    if cur:
        blocks.append(cur)

    if not blocks:
        return ""

    # score blocks by:
    #   - number of rows
    #   - number of columns in header (first row)
    def block_score(block: List[str]) -> Tuple[int, int]:
        header_cols = len(block[0].split(" | "))
        return (len(block), header_cols)

    best = max(blocks, key=block_score)

    # must have at least header + 1 row to produce datapoints in tanq_utils
    if len(best) < 2:
        return ""

    # header must have at least 2 columns
    if len(best[0].split(" | ")) < 2:
        return ""

    return "\n".join(best)

def author_parseable(text: str) -> bool:
    """
    Match the author behavior:
      rows = [tuple(v.strip() for v in line.split(" | ")) for line in lines]
      headers = rows[0]
      datapoints require: table.rows exists and len(headers) > 1
    """
    if not text:
        return False
    lines = (text or "").lower().splitlines()
    if not lines:
        return False
    offset = 1 if lines[0].startswith("title |") else 0
    rows = []
    for line in lines[offset:]:
        # IMPORTANT: author expects exact " | "
        if " | " not in line:
            return False
        rows.append(tuple(v.strip() for v in line.split(" | ")))
    if not rows:
        return False
    headers = rows[0]
    if len(headers) <= 1:
        return False
    if len(rows) < 2:
        return False
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input JSONL")
    ap.add_argument("--out", dest="out", required=True, help="Output JSONL")
    ap.add_argument("--source_key", default="result_openbook_oracle_evidence",
                    help="Key containing model output text (default: result_openbook_oracle_evidence)")
    ap.add_argument("--pred_key", default="prediction_table",
                    help="Key to write normalized prediction table to (default: prediction_table)")
    ap.add_argument("--keep_source", action="store_true",
                    help="Keep the original source_key text in output (default: overwrite not needed but we keep anyway)")
    args = ap.parse_args()

    total = 0
    wrote = 0
    has_any = 0
    parseable = 0
    bad_spacing = 0

    with open(args.inp, "r", encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            total += 1

            src = ex.get(args.source_key, "")
            pred = extract_best_table_block(src)

            if pred:
                has_any += 1
            if pred and author_parseable(pred):
                parseable += 1

            # spacing check: if it contains pipes but not " | ", it's not author-parseable
            if pred and ("|" in pred) and (" | " not in pred):
                bad_spacing += 1

            ex[args.pred_key] = pred
            fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
            wrote += 1

    print("total:", total)
    print("wrote:", wrote)
    print("has_pred_table:", has_any)
    print("author_parseable:", parseable)
    print("bad_spacing:", bad_spacing)
    print("OUT:", args.out)

if __name__ == "__main__":
    main()
