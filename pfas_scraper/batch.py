"""Message Batches: extract many papers at half the API price.

Two steps, because a batch can take minutes to hours (Anthropic guarantees 24 h):
  batch-submit  triage every paper not yet extracted, send ONE batch, record its id in <cache>/_batches.json
  batch-collect check the batch; when it has ended, save each result as <cache>/<paper_id>.json
Then `run <config> --backend cache --cache <cache>` normalizes, QCs and scores exactly as for normal runs.
Papers already in the cache are never sent again, so a submit can be repeated safely.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .extract import SYSTEM_PROMPT, TOOL, build_user_message

LEDGER = "_batches.json"


def _custom_id(paper_id: str, used: set) -> str:
    """Batch ids allow 1-64 of [A-Za-z0-9_-]; keep them unique."""
    base = re.sub(r"[^A-Za-z0-9_-]", "_", paper_id)[:60] or "paper"
    cid, n = base, 1
    while cid in used:
        n += 1
        cid = f"{base[:57]}_{n}"
    used.add(cid)
    return cid


def _ledger(cache: Path) -> list[dict]:
    f = cache / LEDGER
    return json.loads(f.read_text()) if f.exists() else []


def _save_ledger(cache: Path, rows: list[dict]):
    (cache / LEDGER).write_text(json.dumps(rows, indent=1))


def pending_paper_ids(cache: Path) -> set[str]:
    """Papers sent in a batch that has not been collected yet (do not send them twice)."""
    return {pid for b in _ledger(cache) if not b.get("collected") for pid in b["papers"].values()}


def truncated_paper_ids(cache: Path) -> set[str]:
    """Papers whose last batch answer was cut off at the token cap; they are resent with the ceiling."""
    return {pid for b in _ledger(cache) for pid in b.get("truncated", [])}


def submit(items: list[tuple[str, list]], cache: Path, model: str, max_tokens: int, client=None,
           ceiling: int = 64000) -> str | None:
    """items: (paper_id, triaged chunks). Returns the batch id (None if nothing to send)."""
    if not items:
        return None
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    used: set = set()
    requests, ids, caps = [], {}, {}
    cut_off = truncated_paper_ids(cache)
    for paper_id, chunks in items:
        cid = _custom_id(paper_id, used)
        ids[cid] = paper_id
        caps[paper_id] = max(max_tokens, ceiling) if paper_id in cut_off else max_tokens
        requests.append({"custom_id": cid, "params": {
            "model": model, "max_tokens": caps[paper_id], "system": SYSTEM_PROMPT, "tools": [TOOL],
            "tool_choice": {"type": "auto"},
            "messages": [{"role": "user", "content": build_user_message(paper_id, chunks)}]}})
    batch = client.messages.batches.create(requests=requests)
    rows = _ledger(cache)
    rows.append({"id": batch.id, "submitted": time.strftime("%Y-%m-%d %H:%M"), "model": model,
                 "papers": ids, "collected": False, "max_tokens": caps, "ceiling": ceiling})
    _save_ledger(cache, rows)
    return batch.id


def collect(cache: Path, client=None) -> list[str]:
    """Save results of every ended, uncollected batch into the cache. Returns status lines."""
    rows = _ledger(cache)
    if not rows:
        return ["no batches submitted from this cache folder"]
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    lines = []
    for b in rows:
        if b.get("collected"):
            continue
        info = client.messages.batches.retrieve(b["id"])
        c = info.request_counts
        if info.processing_status != "ended":
            lines.append(f"{b['id']}: {info.processing_status} (done {c.succeeded + c.errored + c.canceled + c.expired}"
                         f" of {len(b['papers'])}); check again later")
            continue
        saved, failed, truncated = 0, [], []
        for res in client.messages.batches.results(b["id"]):
            paper_id = b["papers"].get(res.custom_id, res.custom_id)
            if res.result.type != "succeeded":
                failed.append(f"{paper_id} ({res.result.type})")
                continue
            msg = res.result.message
            if msg.stop_reason == "max_tokens" and b.get("max_tokens", {}).get(paper_id, 0) < b.get("ceiling", 0):
                truncated.append(paper_id)   # not cached, so the next batch-submit resends it with the ceiling
                continue
            tool = next((blk for blk in msg.content if blk.type == "tool_use"), None)
            if tool is None:
                failed.append(f"{paper_id} (no tool call, stop={msg.stop_reason})")
                continue
            out = dict(tool.input)
            out["_meta"] = {"backend": "batch", "batch_id": b["id"], "model": msg.model,
                            "input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens,
                            "stop_reason": msg.stop_reason}
            (cache / f"{paper_id}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
            saved += 1
        b["collected"] = True
        b["failed"], b["truncated"] = failed, truncated
        lines.append(f"{b['id']}: ended; saved {saved} extractions"
                     + (f"; failed: {', '.join(failed)}" if failed else "")
                     + (f"; cut off at the token cap: {', '.join(truncated)} (run batch-submit again to resend "
                        "with a higher cap)" if truncated else ""))
    _save_ledger(cache, rows)
    return lines
