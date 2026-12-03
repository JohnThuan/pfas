"""Command line entry point.

  python -m pfas_scraper run  papers.yaml            # ingest -> triage -> extract -> CSV
  python -m pfas_scraper run  papers.yaml --backend cache   # replay saved extractions
  python -m pfas_scraper prompt papers.yaml --paper Meng_et_al_2021   # dump the exact LLM input
  python -m pfas_scraper score papers.yaml           # compare to lab hand-extractions

papers.yaml lists each paper's main PDF, its SI files, and (optionally) a
gold xlsx the lab already hand-extracted.
"""
from __future__ import annotations

import argparse
import csv
import os
import json
import sys
import time
from pathlib import Path

import yaml

from .audit import audit_output
from .env import load_dotenv, preflight_status
from .extract import SYSTEM_PROMPT, build_user_message, get_backend
from .ingest import load_paper
from .normalize import to_rows
from .schema import load_schema
from .triage import triage
from .validate import load_gold, score


def _load_cfg(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    root = (path.parent / cfg.get("root", ".")).resolve()
    for p in cfg["papers"]:
        p["main"] = root / p["main"]
        p["si"] = [root / s for s in p.get("si", [])]
        if p.get("gold"):
            p["gold"] = root / p["gold"]
    cfg["_root"] = root
    return cfg


def _write_csv(path: Path, rows: list[dict], columns: list[str]):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in columns})


def cmd_run(args):
    cfg = _load_cfg(Path(args.config))
    schema = load_schema(cfg["_root"] / cfg.get("database", "Global PFAS Database.xlsx"))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache); cache.mkdir(parents=True, exist_ok=True)
    backend = get_backend(args.backend, cache, args.model)
    summary, overview, combined = [], [], []
    for p in cfg["papers"]:
        if args.paper and p["id"] != args.paper:
            continue
        t0 = time.time()
        cached = cache / f"{p['id']}.json"
        try:
            paper = load_paper(p["id"], p["main"], p["si"])
            tri = triage(paper, schema)
            if args.backend != "cache" and args.resume and cached.exists():
                ext = json.loads(cached.read_text(encoding="utf-8"))   # already paid for: reuse
            else:
                ext = backend.extract(p["id"], tri.keep)
        except FileNotFoundError as e:
            print(f"[skip] {p['id']}: {e}", file=sys.stderr)
            continue
        except Exception as e:   # one bad paper must not kill a batch
            print(f"[fail] {p['id']}: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            summary.append(dict(paper=p["id"], region=p.get("region", ""), sites=0, sites_with_coords=0, rows=0,
                                rows_with_coords=0, values=0, review_items=1, input_tokens=None,
                                output_tokens=None, backend=f"FAILED: {type(e).__name__}", seconds=round(time.time() - t0, 1)))
            continue
        if args.backend != "cache" and not (args.resume and cached.exists()):
            cached.write_text(json.dumps(ext, indent=1, ensure_ascii=False), encoding="utf-8")
        res = to_rows(ext, schema, p.get("article", p["id"]))
        for f in tri.flags:
            res["issues"].insert(0, {"level": "review", "sample": "*", "issue": f, "source": "triage"})
        if ext.get("_meta", {}).get("stop_reason") == "max_tokens":
            res["issues"].insert(0, {"level": "error", "sample": "*", "source": "extract",
                                     "issue": "model output hit the token limit: extraction is INCOMPLETE, split the SI and rerun"})

        stem = f"{p['id']}_PFASDATA"
        _write_csv(out / f"{stem}.csv", res["rows"], list(schema.columns))
        if res["provenance"]:
            _write_csv(out / f"{p['id']}_provenance.csv", res["provenance"], list(res["provenance"][0].keys()))
        if res["sites"]:
            _write_csv(out / f"{p['id']}_sites.csv", res["sites"], list(res["sites"][0].keys()))
        if res["lods"]:   # the lab's per-paper "LODs" tab
            _write_csv(out / f"{p['id']}_LODs.csv", res["lods"], list(res["lods"][0].keys()))
        _write_csv(out / f"{p['id']}_issues.csv", res["issues"], ["level", "sample", "issue", "source"])
        combined += res["rows"]
        (out / f"{p['id']}_triage.json").write_text(json.dumps(tri.log, indent=1))

        n_vals = sum(1 for r in res["rows"] for c in schema.compounds if r.get(c) not in (None, ""))
        n_coords = sum(1 for r in res["rows"] if r.get("Latitude") is not None)
        n_sites = len(res["sites"]); n_site_coords = sum(1 for r in res["sites"] if r["Latitude"] is not None)
        meta = ext.get("_meta", {})
        row = dict(paper=p["id"], region=p.get("region", ""), sites=n_sites, sites_with_coords=n_site_coords,
                   rows=len(res["rows"]),
                   rows_with_coords=n_coords, values=n_vals,
                   review_items=sum(1 for i in res["issues"] if i["level"] in ("review", "error")),
                   input_tokens=meta.get("input_tokens"), output_tokens=meta.get("output_tokens"),
                   backend=meta.get("backend", args.backend), seconds=round(time.time() - t0, 1))
        summary.append(row)
        if res["rows"]:   # one line per paper, in the lab's "Data overview" tab format
            ov = res["overview"]
            region = p.get("region", "")
            types = sorted({r["Sample Type"] for r in res["rows"] if r.get("Sample Type")})
            overview.append({
                "Article (Author et al YYYY)": p.get("article", p["id"]),
                "DOI": f"https://doi.org/{p['doi']}" if p.get("doi") else "",
                "Link to raw googlesheet": "",
                "Number of Samples": len(res["rows"]),
                "Number of Sites": len({(r["Latitude"], r["Longitude"]) for r in res["rows"] if r.get("Latitude") is not None}),
                "Number of PFAS compounds": sum(1 for c in schema.compounds if any(r.get(c) not in (None, "") for r in res["rows"])),
                "Sample Type": "; ".join(types),
                "Region": region.split(" - ")[0], "Country": ov.get("country") or (region.split(" - ")[1] if " - " in region else ""),
                "State": ov.get("state") or "", "Sample Year(s)": ov.get("sample_years") or "",
                "Analysis Method": ov.get("analysis_method"),
                "Collection date": time.strftime("%m/%d/%Y").lstrip("0").replace("/0", "/"),
                "Collected by:": os.environ.get("PFAS_COLLECTED_BY", "LLM scraper"),
                "Added to GH?": "", "Github data link": "",
                "Additional Notes": f"Auto-extracted; {row['review_items']} item(s) to review in {p['id']}_issues.csv",
            })
        print(f"[ok] {p['id']}: {n_sites} sites ({n_site_coords} with coords), {row['rows']} rows ({n_coords} with coords), {n_vals} values, "
              f"{row['review_items']} items to review -> {out / (stem + '.csv')}")
    if summary:
        _write_csv(out / "run_summary.csv", summary, list(summary[0].keys()))
    if overview:
        _write_csv(out / "data_overview.csv", overview, list(overview[0].keys()))
    if combined:   # every paper stacked, same template columns: paste straight into the database
        _write_csv(out / "ALL_PAPERS_PFASDATA.csv", combined, list(schema.columns))
        print(f"\ncombined: {len(combined)} rows from {len(overview)} papers -> {out / 'ALL_PAPERS_PFASDATA.csv'}")


def cmd_prompt(args):
    cfg = _load_cfg(Path(args.config))
    schema = load_schema(cfg["_root"] / cfg.get("database", "Global PFAS Database.xlsx"))
    p = next(x for x in cfg["papers"] if x["id"] == args.paper)
    tri = triage(load_paper(p["id"], p["main"], p["si"]), schema)
    msg = build_user_message(p["id"], tri.keep)
    if args.out:
        Path(args.out).write_text(f"### SYSTEM\n{SYSTEM_PROMPT}\n\n### USER\n{msg}")
        print(f"wrote {len(msg):,} chars (~{len(msg)//4:,} tokens) to {args.out}; flags={tri.flags}")
    else:
        print(msg)


def cmd_score(args):
    cfg = _load_cfg(Path(args.config))
    schema = load_schema(cfg["_root"] / cfg.get("database", "Global PFAS Database.xlsx"))
    out = Path(args.out)
    results = {}
    for p in cfg["papers"]:
        if not p.get("gold"):
            continue
        pred_csv = out / f"{p['id']}_PFASDATA.csv"
        if not pred_csv.exists():
            continue
        with pred_csv.open(encoding="utf-8") as f:
            pred = list(csv.DictReader(f))
        gold = load_gold(p["gold"], schema)
        r = score(pred, gold, schema, zero_is_nd=p.get("gold_zero_is_nd", False))
        results[p["id"]] = r
        c = r["cells"]
        b = r["cell_breakdown"]
        va = "n/a" if r["value_accuracy"] is None else f"{r['value_accuracy']:.1%}"
        print(f"== {p['id']}: rows {r['matched_rows']}/{r['gold_rows']} matched | "
              f"coords {r['coord_accuracy']} | values {c['match']}/{c['match'] + c['mismatch']} "
              f"({va}) | missing {c['missing']} extra {c['extra']}")
        print(f"   missing breakdown: numeric={b['missing_numeric']} censored={b['missing_censored']} text={b['missing_text']}")
        for m in r["mismatches"][:15]:
            print("   mismatch", m)
        if r["unmatched_gold"]:
            print("   gold rows not found:", r["unmatched_gold"][:20])
    (out / "validation.json").write_text(json.dumps(results, indent=1, default=str))


def cmd_audit(args):
    schema = load_schema(Path(args.database)) if args.database else load_schema()
    rows = audit_output(Path(args.out), schema)
    if not rows:
        sys.exit(f"no per-paper *_PFASDATA.csv files found in {args.out}")
    dest = Path(args.out) / "research_readiness.csv"
    _write_csv(dest, rows, list(rows[0].keys()))
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    for r in rows:
        print(f"{r['status']:7s} {r['paper']}: rows={r['rows']} values={r['values']} reasons={r['reasons']}")
    print(f"\nreadiness: {counts} -> {dest}")


def cmd_doctor(args):
    loaded = load_dotenv(args.env)
    if loaded:
        print(f"loaded .env keys: {', '.join(sorted(loaded))}")
    for key, present in preflight_status().items():
        print(f"{key} set: {present}")
    print("note: values are intentionally not printed")


def cmd_fetch(args):
    from .fetch import Fetcher, load_todo, norm_doi, write_manifest
    out = Path(args.out)
    f = Fetcher(out, delay=args.delay)
    items: list[dict] = []
    if args.doi:
        items += [{"doi": norm_doi(d)} for d in args.doi if norm_doi(d)]
    if args.todo:
        items += load_todo(Path(args.todo), regions=args.regions, skip_completed=not args.include_completed)
    if args.search:
        items += f.search_openalex(args.search, per_page=min(args.limit or 25, 200))
    seen, uniq = set(), []
    for it in items:
        if it["doi"].lower() not in seen:
            seen.add(it["doi"].lower()); uniq.append(it)
    items = uniq[: args.limit] if args.limit else uniq
    if not items:
        sys.exit("nothing to fetch: pass --doi, --todo or --search")
    if not f.email:
        print("note: PFAS_CONTACT_EMAIL not set, so Unpaywall is skipped and OpenAlex is slower", file=sys.stderr)
    results = []
    for i, it in enumerate(items, 1):
        r = f.fetch(it)
        results.append(r)
        print(f"[{i}/{len(items)}] {r.status:9s} {r.paper_id or r.doi}  pdf={'y' if r.pdf_path else 'n'} "
              f"si={len(r.si_paths)}  {('; '.join(r.notes))[:140]}")
        write_manifest(results, out)   # rewrite as we go, so a crash keeps progress
    counts = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    print(f"\ndone: {counts}\nmanifest: {out / 'fetch_manifest.csv'}\n"
          f"next:     python -m pfas_scraper run {out / 'papers_auto.yaml'}")


def main(argv=None):
    load_dotenv()
    ap = argparse.ArgumentParser(prog="pfas_scraper")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fe = sub.add_parser("fetch", help="find + download papers and SI (OpenAlex, Unpaywall, publisher pages)")
    fe.add_argument("--todo", help="path to Global PFAS Database.xlsx (reads the 'Paper list - TO DO' tab)")
    fe.add_argument("--regions", nargs="*", default=None, help='e.g. Asia Africa "South America"')
    fe.add_argument("--include-completed", action="store_true")
    fe.add_argument("--doi", nargs="*", help="one or more DOIs")
    fe.add_argument("--search", help='OpenAlex search for new papers, e.g. "PFAS river surface water Vietnam"')
    fe.add_argument("--limit", type=int); fe.add_argument("--delay", type=float, default=1.0)
    fe.add_argument("--out", default="fetched"); fe.set_defaults(fn=cmd_fetch)
    r = sub.add_parser("run"); r.add_argument("config")
    r.add_argument("--backend", default="anthropic", choices=["anthropic", "cache"])
    r.add_argument("--model"); r.add_argument("--paper")
    r.add_argument("--resume", action="store_true", help="reuse saved extractions instead of calling the API again")
    r.add_argument("--out", default="output"); r.add_argument("--cache", default="extractions")
    r.set_defaults(fn=cmd_run)
    pr = sub.add_parser("prompt"); pr.add_argument("config"); pr.add_argument("--paper", required=True)
    pr.add_argument("--out"); pr.set_defaults(fn=cmd_prompt)
    s = sub.add_parser("score"); s.add_argument("config"); s.add_argument("--out", default="output")
    s.set_defaults(fn=cmd_score)
    au = sub.add_parser("audit", help="classify extracted outputs as READY/LIMITED/BLOCKED for model ingestion")
    au.add_argument("--out", default="output")
    au.add_argument("--database", help="path to Global PFAS Database.xlsx; defaults to packaged data_src copy")
    au.set_defaults(fn=cmd_audit)
    d = sub.add_parser("doctor", help="check local credentials without printing secret values")
    d.add_argument("--env", default=".env")
    d.set_defaults(fn=cmd_doctor)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
