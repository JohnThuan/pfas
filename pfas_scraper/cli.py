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
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .audit import audit_output, collect_qc
from .env import load_dotenv, preflight_status
from .extract import SYSTEM_PROMPT, build_user_message, get_backend
from .ingest import load_paper
from .normalize import to_rows
from .schema import load_schema
from .tables import expand
from .triage import triage
from .validate import load_gold, score
from .verify import ground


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
    pool = ThreadPoolExecutor(max_workers=max(1, getattr(args, "workers", 1) or 1))
    try:
        _run(args, pool)
    finally:   # on Ctrl-C, do not start (or pay for) the papers still waiting
        pool.shutdown(wait=False, cancel_futures=True)


def _run(args, pool):
    cfg = _load_cfg(Path(args.config))
    schema = load_schema(cfg["_root"] / cfg.get("database", "Global PFAS Database.xlsx"))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache); cache.mkdir(parents=True, exist_ok=True)
    backend = get_backend(args.backend, cache, args.model)
    summary, overview, combined, needs_si = [], [], [], []

    def read_and_extract(p):
        """The slow part (file conversion + API call). Runs in a worker thread and touches only this paper's files."""
        t = time.time()
        cached = cache / f"{p['id']}.json"
        paper = load_paper(p["id"], p["main"], p["si"])
        tri = triage(paper, schema)
        if (getattr(args, "skip_missing_si", False) and args.backend != "cache" and not cached.exists()
                and any(f.startswith("NO_SI_PROVIDED") for f in tri.flags)):
            return paper, tri, None, time.time() - t
        if args.backend != "cache" and args.resume and cached.exists():
            ext = json.loads(cached.read_text(encoding="utf-8"))   # already paid for: reuse
        else:
            ext = backend.extract(p["id"], tri.keep)
            if args.backend != "cache":   # saved at once, so a crash later never loses a paid result
                cached.write_text(json.dumps(ext, indent=1, ensure_ascii=False), encoding="utf-8")
        return paper, tri, ext, time.time() - t

    papers = [p for p in cfg["papers"] if not args.paper or p["id"] == args.paper]
    jobs = [pool.submit(read_and_extract, p) for p in papers]
    # results are handled in config order, so the output files do not depend on --workers
    for i, p in enumerate(papers):
        t0 = time.time()
        try:
            paper, tri, ext, waited = jobs[i].result()
            jobs[i] = None   # let the paper's text go
            t0 = time.time() - waited
            if ext is None:
                # per-site tables are almost always in the SI; extracting the main text alone
                # costs a call and yields summary statistics we would refuse anyway
                print(f"[needs SI] {p['id']}: skipped extraction, SI cited but not downloaded", file=sys.stderr)
                needs_si.append({"paper": p["id"], "doi": p.get("doi", ""), "reason": tri.flags[0]})
                continue
        except FileNotFoundError as e:
            print(f"[skip] {p['id']}: {e}", file=sys.stderr)
            continue
        except Exception as e:   # one bad paper must not kill a batch
            print(f"[fail] {p['id']}: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            summary.append(dict(paper=p["id"], region=p.get("region", ""), sites=0, sites_with_coords=0, rows=0,
                                rows_with_coords=0, values=0, review_items=1, input_tokens=None,
                                output_tokens=None, backend=f"FAILED: {type(e).__name__}", seconds=round(time.time() - t0, 1)))
            continue
        ext, table_issues = expand(ext, paper.chunks, schema)
        res = to_rows(ext, schema, p.get("article", p["id"]))
        res["issues"] += table_issues
        grounding = ground(ext, paper.chunks)
        for pr in res["provenance"]:
            pr["Grounded"] = grounding["values"].get((pr["Sample Name"], pr["Raw compound"], str(pr["Raw value"])))
            if pr["Grounded"] is None:   # site name was normalized during the join
                pr["Grounded"] = next((v for (s, c, raw), v in grounding["values"].items()
                                       if c == pr["Raw compound"] and raw == str(pr["Raw value"])), "n/a")
        for s in res["sites"]:
            s["Coords grounded"] = grounding["coords"].get(s["Sample Name"], "n/a")
        res["issues"] += grounding["issues"]
        for name in getattr(paper, "skipped", []):
            res["issues"].insert(0, {"level": "review", "sample": "*", "source": "ingest",
                                     "issue": f"SI file could not be read: {name}"})
        for f in tri.flags:
            res["issues"].insert(0, {"level": "review", "sample": "*", "issue": f, "source": "triage"})
        if ext.get("_meta", {}).get("stop_reason") == "max_tokens":
            res["issues"].insert(0, {"level": "error", "sample": "*", "source": "extract",
                                     "issue": "model output hit the token limit: extraction is INCOMPLETE, split the SI and rerun"})

        stem = f"{p['id']}_PFASDATA"
        for row in res["rows"]:   # protocol section 9: every row carries the paper's DOI
            row["DOI"] = p.get("doi", "")
        _write_csv(out / f"{stem}.csv", res["rows"], res["columns"] + ["DOI"])   # template + Water Body + extras + DOI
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
                   grounding_rate=grounding["summary"]["grounding_rate"],
                   values_not_found=grounding["summary"]["values_not_found"],
                   coords_not_found=grounding["summary"]["coords_not_found"],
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
        cols = list(dict.fromkeys(k for r in summary for k in r))   # failed rows carry fewer keys
        _write_csv(out / "run_summary.csv", summary, cols)
    if needs_si:
        _write_csv(out / "needs_si.csv", needs_si, ["paper", "doi", "reason"])
        print(f"{len(needs_si)} paper(s) need their SI before extraction -> {out / 'needs_si.csv'}")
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
        Path(args.out).write_text(f"### SYSTEM\n{SYSTEM_PROMPT}\n\n### USER\n{msg}", encoding="utf-8")
        print(f"wrote {len(msg):,} chars (~{len(msg)//4:,} tokens) to {args.out}; flags={tri.flags}")
    else:
        print(msg)


def cmd_batch_submit(args):
    """Triage every paper not yet extracted and send them as ONE Message Batch (half price)."""
    from .batch import pending_paper_ids, submit
    cfg = _load_cfg(Path(args.config))
    schema = load_schema(cfg["_root"] / cfg.get("database", "Global PFAS Database.xlsx"))
    cache = Path(args.cache); cache.mkdir(parents=True, exist_ok=True)
    waiting = pending_paper_ids(cache)
    items, skipped = [], []
    for p in cfg["papers"]:
        if args.paper and p["id"] != args.paper:
            continue
        if (cache / f"{p['id']}.json").exists() or p["id"] in waiting:
            skipped.append(f"{p['id']} (already extracted or in a batch)")
            continue
        try:
            paper = load_paper(p["id"], p["main"], p["si"])
        except FileNotFoundError as e:
            skipped.append(f"{p['id']} ({e})")
            continue
        tri = triage(paper, schema)
        if args.skip_missing_si and any(f.startswith("NO_SI_PROVIDED") for f in tri.flags):
            skipped.append(f"{p['id']} (SI cited but not downloaded)")
            continue
        items.append((p["id"], tri.keep))
    for s in skipped:
        print("[skip]", s)
    if not items:
        print("nothing to send")
        return
    model = args.model or os.environ.get("PFAS_MODEL", "claude-sonnet-5-5")
    max_tokens = int(os.environ.get("PFAS_MAX_TOKENS", "32000"))
    ceiling = int(os.environ.get("PFAS_MAX_TOKENS_CEILING", "64000"))
    bid = submit(items, cache, model, max_tokens, ceiling=ceiling)
    print(f"submitted {len(items)} papers as batch {bid} (half price; results within 24 h, usually much sooner)\n"
          f"next: python -m pfas_scraper batch-collect --cache {cache}")


def cmd_batch_collect(args):
    from .batch import collect
    for line in collect(Path(args.cache)):
        print(line)
    print(f"then: python -m pfas_scraper run <config> --backend cache --cache {args.cache} --out <output folder>")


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
        strict = "n/a" if r.get("strict_accuracy") is None else f"{r['strict_accuracy']:.1%}"
        print(f"== {p['id']}: rows {r['matched_rows']}/{r['gold_rows']} matched | "
              f"coords {r['coord_accuracy']} | values {c['match']}/{c['match'] + c['mismatch']} "
              f"({va} of compared, {strict} including omitted) | "
              f"missing {c['missing']} extra {c['extra']} | unit-scale mismatches {r.get('magnitude_mismatches', 0)}")
        print(f"   missing breakdown: numeric={b['missing_numeric']} censored={b['missing_censored']} text={b['missing_text']}")
        for m in r["mismatches"][:15]:
            print("   mismatch", m)
        if r["unmatched_gold"]:
            print("   gold rows not found:", r["unmatched_gold"][:20])
        if r.get("other_matrix_rows"):
            print(f"   not scored: {r['other_matrix_rows']} rows in matrices the gold sheet does not cover "
                  f"({', '.join(r['other_matrix_types'])})")
    (out / "validation.json").write_text(json.dumps(results, indent=1, default=str))
    if not results:
        sys.exit(f"no scored papers: no *_PFASDATA.csv in {out} for papers with a gold file")
    tot = {k: sum(r["cells"][k] for r in results.values()) for k in ("match", "mismatch", "missing")}
    compared = tot["match"] + tot["mismatch"]
    if compared:
        print(f"\nOVERALL {len(results)} papers: {tot['match']}/{compared} values correct "
              f"({tot['match'] / compared:.1%}), {tot['missing']} gold cells not extracted, "
              f"{sum(r.get('magnitude_mismatches', 0) for r in results.values())} unit-scale errors")
    if args.fail_under is not None:
        bad = [k for k, r in results.items()
               if r["value_accuracy"] is not None and r["value_accuracy"] < args.fail_under]
        if bad:
            sys.exit(f"below {args.fail_under:.0%} value accuracy: {', '.join(bad)}")


def cmd_audit(args):
    schema = load_schema(Path(args.database)) if args.database else load_schema()
    rows = audit_output(Path(args.out), schema)
    if not rows:
        sys.exit(f"no per-paper *_PFASDATA.csv files found in {args.out}")
    dest = Path(args.out) / "research_readiness.csv"
    _write_csv(dest, rows, list(rows[0].keys()))
    findings = collect_qc(Path(args.out), schema)
    fq = Path(args.out) / "qc_findings.csv"
    _write_csv(fq, findings, ["paper", "level", "sample", "issue", "source"])
    print(f"qc findings: {len(findings)} -> {fq}")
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
    from .fetch import Fetcher, already_fetched, load_todo, norm_doi, write_manifest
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
    results = already_fetched(out)
    have = {r.doi.lower() for r in results}
    if have & seen:
        print(f"{len(have & seen)} already fetched into {out}, skipping them")
    uniq = [it for it in uniq if it["doi"].lower() not in have]
    items = uniq[: args.limit] if args.limit else uniq
    if not items and have & seen:
        return
    if not items:
        sys.exit("nothing to fetch: pass --doi, --todo or --search")
    if not f.email:
        print("note: PFAS_CONTACT_EMAIL not set, so Unpaywall is skipped and OpenAlex is slower", file=sys.stderr)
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


def cmd_attach(args):
    """After saving files by hand into <fetched>/<paper_id>/, rebuild papers_auto.yaml and list what is still missing."""
    from .fetch import attach
    out = Path(args.folder)
    changed, missing = attach(out)
    _write_csv(out / "missing_files.csv", [
        {"paper_id": r.paper_id, "link": f"https://doi.org/{r.doi}", "title": r.title,
         "need": {"pdf_only": "SI", "si_only": "PDF"}.get(r.status, "PDF + SI"), "save_in": str(out / r.paper_id)}
        for r in missing], ["paper_id", "need", "link", "save_in", "title"])
    if changed:
        print(f"updated: {', '.join(changed)}\n(delete their .json in the extractions folder if they were extracted before)")
    print(f"{len(missing)} paper(s) still missing files -> {out / 'missing_files.csv'}")


def cmd_discover(args):
    from .discover import DEFAULT_QUERY, Discoverer, write_candidates
    rows = Discoverer().search(args.query or DEFAULT_QUERY, years=(args.year_from, args.year_to),
                               oa_only=args.oa_only, limit=args.limit)
    dest = Path(args.out)
    write_candidates(rows, dest)
    counts = {}
    for r in rows:
        counts[r["decision"]] = counts.get(r["decision"], 0) + 1
    print(f"{len(rows)} candidates: {counts} -> {dest}")


def _schema_for(args):
    return load_schema(Path(args.database)) if getattr(args, "database", None) else load_schema()


def cmd_build(args):
    from .build import build
    card = build([Path(o) for o in args.out], _schema_for(args), Path(args.dest),
                 statuses=tuple(args.statuses), require_coords=not args.allow_no_coords,
                 require_year=not args.allow_no_year)
    print(json.dumps({k: card[k] for k in ("papers_seen", "papers_by_status", "papers_contributing", "samples",
                                           "measurements", "detected_measurements", "excluded_rows",
                                           "excluded_by_reason")}, indent=1))
    print(f"dataset -> {Path(args.dest) / 'GLOBAL_PFAS_long.csv'} (and _wide.csv, dataset_card.json)")


def _title_key(title) -> str | None:
    t = re.sub(r"[^a-z0-9]+", "", str(title or "").lower())
    return t if len(t) >= 30 else None


def cmd_pipeline(args):
    """discover -> screen -> fetch -> extract -> QC/grounding -> audit -> global dataset.

    Safe to rerun on a schedule: DOIs already fetched in an earlier batch are never
    fetched or paid for again, and a batch that crashed mid-way is picked up next time."""
    import argparse as _ap
    from .build import build
    from .discover import DEFAULT_QUERY, Discoverer, write_candidates
    from .fetch import Fetcher, load_todo, write_manifest

    work = Path(args.work)
    batches = work / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    seen_titles: set[str] = set()   # preprint and journal version of one paper have different DOIs
    for man in batches.glob("*/fetched/fetch_manifest.csv"):
        with man.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seen.add(r["doi"].lower())
                if _title_key(r.get("title")):
                    seen_titles.add(_title_key(r.get("title")))

    # 1-2) discover + screen
    cands: list[dict] = []
    if args.todo:
        cands += [{**t, "decision": "include", "reason": "lab TO DO list", "has_pmcid": False, "oa_status": ""}
                  for t in load_todo(Path(args.todo), regions=args.regions)]
    if not args.no_discover:
        found = Discoverer().search(args.query or DEFAULT_QUERY, years=(args.year_from, args.year_to),
                                    oa_only=args.oa_only, limit=args.discover_limit)
        write_candidates(found, work / "candidates.csv")
        cands += found
    wanted = {"include", "maybe"} if args.include_maybe else {"include"}
    queue, dup, dup_titles = [], set(), set()
    for c in cands:
        d, t = c["doi"].lower(), _title_key(c.get("title"))
        if c["decision"] not in wanted or d in seen or d in dup or (t and (t in seen_titles or t in dup_titles)):
            continue
        dup.add(d)
        if t:
            dup_titles.add(t)
        queue.append(c)
    # open access with a PMCID first: those are the papers whose SI we can actually get
    queue.sort(key=lambda c: (not c.get("has_pmcid"), c.get("oa_status") in ("", "closed")))
    print(f"screen: {len(cands)} candidates, {len(seen)} already processed, {len(queue)} new; "
          f"up to {args.rounds} x {args.max_papers} this run")

    can_extract = args.backend == "cache" or bool(os.environ.get("ANTHROPIC_API_KEY"))
    for rnd in range(args.rounds):
        picked = queue[rnd * args.max_papers:(rnd + 1) * args.max_papers]
        # 3) fetch into a new batch
        if picked:
            batch = batches / f"{time.strftime('%Y%m%d-%H%M%S')}-r{rnd + 1}"
            fdir = batch / "fetched"
            fetcher = Fetcher(fdir, delay=args.delay)
            results = []
            for i, it in enumerate(picked, 1):
                r = fetcher.fetch(it)
                results.append(r)
                write_manifest(results, fdir)
                print(f"[round {rnd + 1} fetch {i}/{len(picked)}] {r.status:9s} {r.paper_id or r.doi} "
                      f"si={len(r.si_paths)}")

        # 4) extract every batch that has not been extracted yet (including crashed ones)
        for batch in sorted(batches.iterdir()):
            cfg = batch / "fetched" / "papers_auto.yaml"
            if not cfg.exists() or (batch / "output" / "run_summary.csv").exists():
                continue
            if not can_extract:
                print(f"[wait] {batch.name}: fetched, not extracted (set ANTHROPIC_API_KEY)")
                continue
            print(f"\n== extracting {batch.name}")
            cmd_run(_ap.Namespace(config=str(cfg), backend=args.backend, model=args.model, paper=None, resume=True,
                                  workers=int(os.environ.get("PFAS_WORKERS", "4")),
                                  out=str(batch / "output"), cache=str(batch / "extractions"),
                                  skip_missing_si=not args.extract_without_si))
        if not picked:
            break

    # 5-6) audit + global dataset over every batch (plus older output folders if given)
    outs = [b / "output" for b in sorted(batches.iterdir()) if (b / "output").exists()]
    outs += [Path(o) for o in (args.also or [])]
    if not outs:
        print("nothing extracted yet")
        return
    card = build(outs, _schema_for(args), work / "dataset")
    print(f"\ndataset: {card['samples']} samples, {card['measurements']} measurements "
          f"({card['detected_measurements']} detected) from {card['papers_contributing']} papers; "
          f"{card['excluded_rows']} rows excluded -> {work / 'dataset'}")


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
    bs = sub.add_parser("batch-submit", help="send every not-yet-extracted paper as one Message Batch (half price)")
    bs.add_argument("config"); bs.add_argument("--cache", default="extractions"); bs.add_argument("--model")
    bs.add_argument("--paper"); bs.add_argument("--skip-missing-si", action="store_true")
    bs.set_defaults(fn=cmd_batch_submit)
    bc = sub.add_parser("batch-collect", help="save finished batch results into the cache folder")
    bc.add_argument("--cache", default="extractions"); bc.set_defaults(fn=cmd_batch_collect)
    at = sub.add_parser("attach", help="pick up PDFs/SI saved by hand into <fetched>/<paper_id>/ and list what is missing")
    at.add_argument("folder", nargs="?", default="fetched"); at.set_defaults(fn=cmd_attach)
    r = sub.add_parser("run"); r.add_argument("config")
    r.add_argument("--backend", default="anthropic", choices=["anthropic", "cache"])
    r.add_argument("--model"); r.add_argument("--paper")
    r.add_argument("--workers", type=int, default=int(os.environ.get("PFAS_WORKERS", "4")),
                   help="papers extracted at the same time (default 4); lower it if the API keeps answering 429")
    r.add_argument("--resume", action="store_true", help="reuse saved extractions instead of calling the API again")
    r.add_argument("--out", default="output"); r.add_argument("--cache", default="extractions")
    r.add_argument("--skip-missing-si", action="store_true",
                   help="don't pay to extract papers that cite SI tables we failed to download")
    r.set_defaults(fn=cmd_run)
    di = sub.add_parser("discover", help="OpenAlex search + screen, writes candidates.csv (no downloads)")
    di.add_argument("--query"); di.add_argument("--year-from", type=int, default=2005)
    di.add_argument("--year-to", type=int, default=2100); di.add_argument("--oa-only", action="store_true")
    di.add_argument("--limit", type=int); di.add_argument("--out", default="candidates.csv")
    di.set_defaults(fn=cmd_discover)
    b = sub.add_parser("build", help="merge outputs into the global model-ready dataset")
    b.add_argument("--out", nargs="+", default=["output"]); b.add_argument("--dest", default="dataset")
    b.add_argument("--statuses", nargs="+", default=["READY", "LIMITED"])
    b.add_argument("--allow-no-coords", action="store_true"); b.add_argument("--allow-no-year", action="store_true")
    b.add_argument("--database"); b.set_defaults(fn=cmd_build)
    pl = sub.add_parser("pipeline", help="discover -> fetch -> extract -> QC -> global dataset; safe to rerun")
    pl.add_argument("--work", default="pipeline"); pl.add_argument("--max-papers", type=int, default=25)
    pl.add_argument("--rounds", type=int, default=1, help="batches to fetch + extract in this run")
    pl.add_argument("--query"); pl.add_argument("--year-from", type=int, default=2005)
    pl.add_argument("--year-to", type=int, default=2100); pl.add_argument("--oa-only", action="store_true")
    pl.add_argument("--discover-limit", type=int, help="cap OpenAlex results (default: all)")
    pl.add_argument("--no-discover", action="store_true"); pl.add_argument("--include-maybe", action="store_true")
    pl.add_argument("--todo", help="also queue the lab TO DO list from Global PFAS Database.xlsx")
    pl.add_argument("--regions", nargs="*")
    pl.add_argument("--backend", default="anthropic", choices=["anthropic", "cache"]); pl.add_argument("--model")
    pl.add_argument("--extract-without-si", action="store_true")
    pl.add_argument("--also", nargs="*", help="older output folders to include in the dataset")
    pl.add_argument("--delay", type=float, default=1.0); pl.add_argument("--database")
    pl.set_defaults(fn=cmd_pipeline)
    pr = sub.add_parser("prompt"); pr.add_argument("config"); pr.add_argument("--paper", required=True)
    pr.add_argument("--out"); pr.set_defaults(fn=cmd_prompt)
    s = sub.add_parser("score"); s.add_argument("config"); s.add_argument("--out", default="output")
    s.add_argument("--fail-under", type=float, help="exit 1 if any paper's value accuracy is below this, e.g. 0.98")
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
