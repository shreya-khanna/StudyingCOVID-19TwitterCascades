"""
score_perspective.py
--------------------
Score unique parent and child texts from data/offline_intensity_sample.csv
with the Google Perspective API.

Ordering:
  Texts whose claim reaches depth >= 4 are scored first.

Output:
  data/perspective_scores.jsonl   - one JSON object per scored text (appended)
  data/perspective_errors.jsonl   - permanent failures only: empty text /
                                    unsupported language (appended)
  data/id_to_text.jsonl           - mapping of every id -> text, for joining
                                    scores back to the original pairs

Restart behaviour:
  - Already-scored ids (from perspective_scores.jsonl) are skipped.
  - Permanently-errored ids (from perspective_errors.jsonl) are skipped.
  - Transient failures (429 exhausted, 5xx, network errors) are NOT recorded,
    so they are retried on the next run.
  - 401/403 stop the run immediately.

Usage:
  PERSPECTIVE_API_KEY=<key> python score_perspective.py [--limit N]
  PERSPECTIVE_API_KEY=<key> python score_perspective.py --ids-file data/pilot_ids.json
  (The key is also read from a .env file in the same directory.)
"""

import argparse
import csv
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_DIR     = Path(__file__).resolve().parent / "data"
INPUT_CSV    = DATA_DIR / "offline_intensity_sample.csv"
SCORES_JSONL = DATA_DIR / "perspective_scores.jsonl"
ERRORS_JSONL = DATA_DIR / "perspective_errors.jsonl"
ID_MAP_JSONL = DATA_DIR / "id_to_text.jsonl"

API_URL = (
    "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze?key={key}"
)

REQUESTED_ATTRIBUTES = [
    "TOXICITY",
    "SEVERE_TOXICITY",
    "IDENTITY_ATTACK",
    "INSULT",
    "PROFANITY",
    "THREAT",
]

SLEEP_BETWEEN_REQUESTS = 1.1   # seconds after every request (including failures)
RATE_LIMIT_WAIT        = 60    # seconds to wait on HTTP 429
MAX_RETRIES            = 3     # retries for 429 / 5xx / network errors
DEPTH_THRESHOLD        = 4     # claims reaching this depth go first


# ---------------------------------------------------------------------------
# .env loader
# ---------------------------------------------------------------------------

def _load_env_file(env_path: Path) -> dict:
    """Parse a simple KEY=VALUE .env file."""
    env: dict = {}
    if not env_path.exists():
        return env
    with open(env_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip("'\"")
    return env


# ---------------------------------------------------------------------------
# Build the ordered list of unique texts to score
# ---------------------------------------------------------------------------

def build_text_queue(csv_path: Path) -> tuple[list, dict]:
    """
    Returns:
        queue   : ordered list of {"id": str, "text": str, "priority": int}
        id_map  : dict mapping every id -> {"text": str, "aliases": [str]}

    Deduplication rules:
      1. tweet_id and parent_id share the same id space (no p_/c_ prefix).
         The first time an id is encountered, that text is canonical.
      2. If a DIFFERENT id has exactly the same text, the second id is recorded
         as an alias of the first (shares its canonical id for scoring).

    Priority 0 = claim reaches depth >= DEPTH_THRESHOLD  (scored first).
    Priority 1 = all other claims.
    """
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    deep_claims = {
        r["claim_number"]
        for r in rows
        if int(r["depth"]) >= DEPTH_THRESHOLD
    }

    seen_ids    = {}   # id   -> entry dict (canonical)
    seen_texts  = {}   # text -> canonical id
    bucket_deep    = []
    bucket_shallow = []

    def _add(text_id: str, text: str, priority: int) -> None:
        # Already seen this exact id
        if text_id in seen_ids:
            if priority < seen_ids[text_id]["priority"]:
                seen_ids[text_id]["priority"] = priority
            return

        # Different id, same text -> alias the canonical id
        if text in seen_texts:
            canonical_id = seen_texts[text]
            seen_ids[text_id] = seen_ids[canonical_id]   # point at same entry
            return

        # Genuinely new
        entry = {"id": text_id, "text": text, "priority": priority}
        seen_ids[text_id]  = entry
        seen_texts[text]   = text_id
        if priority == 0:
            bucket_deep.append(entry)
        else:
            bucket_shallow.append(entry)

    for row in rows:
        priority = 0 if row["claim_number"] in deep_claims else 1

        parent_text = (row.get("parent_text") or "").strip()
        child_text  = (row.get("child_text")  or "").strip()

        if parent_text:
            _add(row["parent_id"], parent_text, priority)
        if child_text:
            _add(row["tweet_id"], child_text, priority)

    # id_map: every raw id -> its canonical id (for joining back)
    # We need to expose alias -> canonical mapping.
    # Build it from seen_ids: if two ids map to the same entry object, one is
    # the canonical (its entry["id"] == that id) and the other is an alias.
    canonical_entries = {}  # id -> entry, only canonical ones
    for tid, entry in seen_ids.items():
        if entry["id"] == tid:
            canonical_entries[tid] = entry

    id_map = {}  # every id -> canonical id
    for tid, entry in seen_ids.items():
        id_map[tid] = entry["id"]

    queue = bucket_deep + bucket_shallow
    # Remove duplicates (same object can appear at most once, but double-check)
    seen_entry_ids = set()
    deduped_queue = []
    for e in queue:
        if id(e) not in seen_entry_ids:
            seen_entry_ids.add(id(e))
            deduped_queue.append(e)

    return deduped_queue, id_map


# ---------------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------------

def _load_done_ids(path: Path) -> set:
    """Load ids already present in a JSONL file."""
    done = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "id" in obj:
                    done.add(obj["id"])
            except json.JSONDecodeError:
                pass
    return done


# ---------------------------------------------------------------------------
# Perspective API call
# ---------------------------------------------------------------------------

# HTTP 400 is always treated as a permanent error (bad input, unsupported
# language, empty text, etc.) – the full response body is logged.


class PermanentAPIError(Exception):
    """Raised for language / empty-text 400 errors that should not be retried."""


class FatalAuthError(Exception):
    """Raised for 401/403 - stops the run."""


def _call_perspective(text: str, api_key: str) -> dict:
    """
    POST one text to Perspective.

    Raises:
        PermanentAPIError  - any HTTP 400 (bad input, unsupported language, etc.)
        FatalAuthError     - 401 / 403
        urllib.error.HTTPError  - other HTTP errors (caller may retry)
        urllib.error.URLError   - network errors (caller may retry)
        socket.timeout          - timeout (caller may retry)
    """
    payload = {
        "comment": {"text": text},
        "doNotStore": True,
        "requestedAttributes": {attr: {} for attr in REQUESTED_ATTRIBUTES},
    }
    data = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        API_URL.format(key=api_key),
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise FatalAuthError(f"HTTP {exc.code} - check your API key.") from exc
        try:
            body = exc.read().decode("utf-8")
        except Exception:
            body = ""
        if exc.code == 400:
            # All 400s are permanent: bad input, unsupported language, empty text, etc.
            raise PermanentAPIError(f"HTTP 400: {body}") from exc
        raise   # let caller retry (429, 5xx, etc.)


# Transient retry-able exception types
_TRANSIENT = (urllib.error.URLError, socket.timeout)


def score_text(text_id: str, text: str, api_key: str) -> tuple:
    """
    Returns:
        ("ok",   response_dict)  on success
        ("perm", error_msg)      on permanent error -> log to errors file
        ("transient", error_msg) on exhausted retries -> do NOT log, retry next run

    Always sleeps SLEEP_BETWEEN_REQUESTS *outside* this function.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = _call_perspective(text, api_key)
            return ("ok", resp)

        except PermanentAPIError as exc:
            return ("perm", str(exc))

        except FatalAuthError:
            raise   # propagate to main -> stops run

        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                wait = RATE_LIMIT_WAIT
                print(
                    f"  [429] Rate limited (attempt {attempt}/{MAX_RETRIES})."
                    f" Waiting {wait}s ..."
                )
                time.sleep(wait)
                time.sleep(SLEEP_BETWEEN_REQUESTS)
            elif 500 <= exc.code < 600:
                wait = 5 * attempt
                print(
                    f"  [HTTP {exc.code}] Server error (attempt {attempt}/{MAX_RETRIES})."
                    f" Waiting {wait}s ..."
                )
                time.sleep(wait)
            else:
                # Unexpected non-transient HTTP error
                print(f"  [HTTP {exc.code}] Unhandled HTTP error for {text_id}: {exc}")
                return ("transient", f"HTTP {exc.code}")

        except _TRANSIENT as exc:
            wait = 5 * attempt
            print(
                f"  [NET] Network error (attempt {attempt}/{MAX_RETRIES}):"
                f" {exc}. Waiting {wait}s ..."
            )
            time.sleep(wait)

        if attempt == MAX_RETRIES:
            print(f"  [GIVE UP] Exhausted retries for {text_id}. Will retry next run.")
            return ("transient", f"exhausted after {MAX_RETRIES} attempts")

    return ("transient", "unknown")


# ---------------------------------------------------------------------------
# JSONL append helper
# ---------------------------------------------------------------------------

def _append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _fmt_duration(seconds: float) -> str:
    td = timedelta(seconds=int(seconds))
    h, rem = divmod(td.seconds, 3600)
    m, s   = divmod(rem, 60)
    if td.days:
        h += td.days * 24
    return f"{h:02d}h {m:02d}m {s:02d}s"


# ---------------------------------------------------------------------------
# Non-English heuristic (no external deps)
# ---------------------------------------------------------------------------

import re as _re

_CJK_RE    = _re.compile(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]')
_ARABIC_RE = _re.compile(r'[\u0600-\u06ff]')


def _looks_non_english(text: str) -> bool:
    t = text[:300]
    if _CJK_RE.search(t):    return True
    if _ARABIC_RE.search(t): return True
    non_ascii = sum(1 for c in t if ord(c) > 127)
    return (non_ascii / max(len(t), 1)) > 0.15


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Score texts with Perspective API.")
    parser.add_argument(
        "--limit", type=int, default=None, metavar="N",
        help="Process at most N texts (for quick test runs)."
    )
    parser.add_argument(
        "--ids-file", type=Path, default=None, metavar="PATH",
        help="JSON file with an 'ids' list (e.g. data/pilot_ids.json). "
             "Only texts whose id appears in this list are scored. "
             "Already-scored ids are still skipped."
    )
    args = parser.parse_args()

    # --- Load API key ---
    repo_root = Path(__file__).resolve().parent
    env_vars  = _load_env_file(repo_root / ".env")
    api_key   = os.environ.get("PERSPECTIVE_API_KEY") or env_vars.get("PERSPECTIVE_API_KEY")

    if not api_key:
        sys.exit(
            "[ERROR] PERSPECTIVE_API_KEY not found in environment or .env file.\n"
            "Set it with:  $env:PERSPECTIVE_API_KEY = '<your-key>'  (PowerShell)\n"
            "          or: export PERSPECTIVE_API_KEY=<your-key>     (bash)"
        )

    print("API key loaded. (not shown)")

    # --- Build text queue ---
    print(f"\nReading {INPUT_CSV} ...")
    queue, id_map = build_text_queue(INPUT_CSV)
    total_unique = len(queue)

    # --- Write / update id_to_text.jsonl ---
    existing_id_map = _load_done_ids(ID_MAP_JSONL)   # ids already written
    with open(ID_MAP_JSONL, "a", encoding="utf-8") as fh:
        for raw_id, canonical_id in id_map.items():
            if raw_id not in existing_id_map:
                fh.write(json.dumps({"id": raw_id, "canonical_id": canonical_id},
                                    ensure_ascii=False) + "\n")

    # --- Load already-done ids (scores + permanent errors only) ---
    scored_ids   = _load_done_ids(SCORES_JSONL)
    perm_err_ids = _load_done_ids(ERRORS_JSONL)
    skip_ids     = scored_ids | perm_err_ids

    # --- Apply --ids-file filter (pilot mode) ---
    pilot_ids: set | None = None
    if args.ids_file is not None:
        ids_path = args.ids_file
        if not ids_path.is_absolute():
            ids_path = Path(__file__).resolve().parent / ids_path
        with open(ids_path, "r", encoding="utf-8") as fh:
            pilot_ids = set(json.load(fh)["ids"])
        # Restrict queue to pilot ids; preserve existing priority order
        queue = [e for e in queue if e["id"] in pilot_ids]
        # Also add any pilot id that had no entry in the queue (already-deduped alias)
        queued_ids = {e["id"] for e in queue}
        missing = pilot_ids - queued_ids - skip_ids
        if missing:
            print(f"  [warn] {len(missing)} pilot id(s) not in queue "
                  f"(aliases or already done): {sorted(missing)[:5]} ...")
        total_unique = len(queue)

    # --- Non-English report (over the active queue only) ---
    non_en_count = sum(1 for e in queue if _looks_non_english(e["text"]))

    todo = [e for e in queue if e["id"] not in skip_ids]
    if args.limit is not None:
        todo = todo[: args.limit]
    already_done = total_unique - len([e for e in queue if e["id"] not in skip_ids])

    # --- Print summary ---
    deep_count    = sum(1 for e in queue if e["priority"] == 0)
    shallow_count = total_unique - deep_count

    print()
    print("=" * 62)
    if pilot_ids is not None:
        print(f"  ** PILOT MODE  --ids-file {args.ids_file} **")
    print(f"  Unique texts to score (id + text dedup) : {total_unique:,}")
    print(f"    Priority 0  (depth >= {DEPTH_THRESHOLD}, scored first) : {deep_count:,}")
    print(f"    Priority 1  (shallower claims)         : {shallow_count:,}")
    print(f"  Already scored / permanently errored    : {already_done:,}")
    print(f"  Looks non-English (heuristic)           : {non_en_count:,}")
    print(f"  Remaining this run                      : {len(todo):,}")
    if args.limit is not None:
        print(f"  ** --limit {args.limit} active **")
    if todo:
        eta_s    = len(todo) * SLEEP_BETWEEN_REQUESTS
        eta_wall = datetime.now() + timedelta(seconds=eta_s)
        print(f"  Est. time  ({SLEEP_BETWEEN_REQUESTS}s/req)              : {_fmt_duration(eta_s)}")
        print(f"  ETA (wall clock)                        : {eta_wall.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 62)

    print("""
Non-English texts ({non_en_count} heuristic hits out of {total_unique}):
  Strategy options
  ----------------
  A) Drop 'languages': ['en'] from the payload so Perspective auto-detects.
     It supports EN, ES, FR, DE, IT, PT, RU, ZH, JA, KO, AR + others.
     Non-supported languages will return a 400 -> logged to errors file.
     Recommendation: use this approach (minimal change, handles most cases).

  B) Pre-filter: skip all heuristically-detected non-English texts, log
     them to errors immediately, never calling the API.
     Downside: the heuristic has false positives (e.g. tweets with a
     few accented Latin chars).

  C) Hybrid: drop the 'languages' field (option A) and let the API decide;
     on 400 language errors, log to perspective_errors.jsonl and continue.
     This is already what the current code does.

  Default behaviour of this script: option C (drop explicit language list,
  let the API auto-detect; log 400 language errors permanently).
""".format(non_en_count=non_en_count, total_unique=total_unique))

    if not todo:
        print("Nothing left to score. Exiting.")
        return

    # --- Score loop ---
    t_run_start = time.perf_counter()
    width       = len(str(len(todo)))
    scored_ok   = 0
    perm_errors = 0
    transient_errors = 0

    for i, entry in enumerate(todo, start=1):
        text_id = entry["id"]
        text    = entry["text"]

        # ETA
        elapsed = time.perf_counter() - t_run_start
        if i > 1 and elapsed > 0:
            rate    = (i - 1) / elapsed
            remaining = len(todo) - (i - 1)
            eta_str = f"ETA {_fmt_duration(remaining / rate)}"
        else:
            eta_str = "calculating..."

        print(f"[{i:{width}}/{len(todo)}] id={text_id}  {eta_str}")

        outcome, payload = score_text(text_id, text, api_key)

        if outcome == "ok":
            attr_scores = payload.get("attributeScores", {})
            scores = {
                attr: attr_scores[attr]["summaryScore"]["value"]
                for attr in REQUESTED_ATTRIBUTES
                if attr in attr_scores
            }
            _append_jsonl(SCORES_JSONL, {
                "id":        text_id,
                "scores":    scores,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            scored_ok += 1

        elif outcome == "perm":
            # Log permanently - will be skipped on restart
            _append_jsonl(ERRORS_JSONL, {
                "id":           text_id,
                "reason":       payload,
                "text_snippet": text[:120],
                "timestamp":    datetime.now(timezone.utc).isoformat(),
            })
            perm_errors += 1
            print(f"  [PERM ERROR] Logged {text_id} to errors file.")

        else:  # transient - do NOT log, will retry next run
            transient_errors += 1

        # Always sleep after every request (including failures)
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    elapsed_total = time.perf_counter() - t_run_start
    print()
    print(f"Run complete in {_fmt_duration(elapsed_total)}.")
    print(f"  Scored OK         : {scored_ok}")
    print(f"  Permanent errors  : {perm_errors}  (logged to errors file)")
    print(f"  Transient errors  : {transient_errors}  (will retry next run)")
    print(f"  Scores -> {SCORES_JSONL}")
    print(f"  Errors -> {ERRORS_JSONL}")
    print(f"  ID map -> {ID_MAP_JSONL}")


if __name__ == "__main__":
    main()
