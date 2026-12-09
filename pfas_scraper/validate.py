"""Score scraper output against a lab hand-extraction (the "gold" xlsx).

Matching: rows are matched on (sample name, sample type); if the gold sheet
has one row per name, type is ignored. Cells are compared only for
compounds that BOTH files report for that row, plus we count what each side
has that the other doesn't.

  numeric vs numeric -> match if within 2% (rounding differences)
  censored vs censored (ND, <LOQ, <0.05, NF, 0 in some lab sheets) -> match
  numeric vs censored -> mismatch
  coordinates -> match if within 0.001 deg (~100 m)
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import openpyxl

from .schema import LabSchema

CENSORED = re.compile(r"^(nd|nf|n\.d\.?|bdl|<.*|not detected)$", re.I)
KIND_LABEL = {"num": "numeric", "cen": "censored", "txt": "text"}


_SITE_PREFIX = re.compile(r"^(?:SITES?|STATIONS?|STNS?|STS?|SAMPLES?|SAMPLINGSITES?|POINTS?|PTS?|S)(?=\d)")


def _skey(name) -> str:
    """'Site 1', 'S1', 'Station 1', '1' -> '1': papers and hand sheets label the same site differently."""
    if isinstance(name, float) and name.is_integer():   # Excel stores site "1" as 1.0
        name = int(name)
    name = re.sub(r"^(\d+)\.0$", r"\1", str(name).strip())
    k = re.sub(r"[\s_\-()\[\]#.]+", "", name).upper()
    return _SITE_PREFIX.sub("", k)


def _cell(v):
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return None
    if isinstance(v, (int, float)):
        return ("num", float(v))
    s = str(v).strip()
    if CENSORED.match(s):
        return ("cen", s)
    try:
        return ("num", float(s.replace(",", "")))
    except ValueError:
        return ("txt", s)


def load_gold(path: Path, schema: LabSchema, sheet: str = "Global Data Template") -> list[dict]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet] if sheet in wb.sheetnames else wb.worksheets[0]
    rows = [r for r in ws.iter_rows(values_only=True) if any(c is not None for c in r)]
    header = [str(h).strip() if h else "" for h in rows[0]]
    out = []
    for r in rows[1:]:
        d = dict(zip(header, r))
        if d.get("Sample Name") is None:
            continue
        if not any(_cell(d.get(c)) and _cell(d.get(c))[0] != "txt" for c in schema.compounds):
            continue   # e.g. a date the lab kept although every compound is "NA": no measurements
        out.append(d)
    return out


_DATE_SUFFIX = re.compile(r"_(\d{4}-\d{2}-\d{2})(?: \d{1,2}:\d{2})?(?:_r\d+)?$")
DATE_COL = "Sample Date (MM/DD/YYY)"


def _date_key(v) -> str | None:
    if v in (None, ""):
        return None
    if isinstance(v, datetime):
        return f"{v.month}/{v.day}/{v.year}"
    s = str(v).strip()
    m = re.match(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
        return f"{mo}/{d}/{y}"
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    return f"{int(m.group(1))}/{int(m.group(2))}/{m.group(3)}" if m else s


def score(pred_rows: list[dict], gold_rows: list[dict], schema: LabSchema,
          zero_is_nd: bool = False) -> dict:
    # compare only the matrices the hand sheet covers (e.g. water only); other matrices are reported, not scored
    gold_types = {g.get("Sample Type") for g in gold_rows if g.get("Sample Type")}
    # a row in another matrix is set aside only when the same sample also has a row in a gold matrix
    # (water + sediment from one site); a bay site the sheet calls Surface Water is still compared
    in_gold_type = {_skey(p["Sample Name"]) for p in pred_rows if p.get("Sample Type") in gold_types}
    other_matrix = [p for p in pred_rows if gold_types and p.get("Sample Type") not in gold_types
                    and _skey(p["Sample Name"]) in in_gold_type]
    pred_rows = [p for p in pred_rows if p not in other_matrix]
    gold_names = [_skey(g["Sample Name"]) for g in gold_rows]
    use_type = len(set(gold_names)) < len(gold_names)
    # time series: the lab repeats the site name on every date, the scraper suffixes the date
    use_date = len({(n, g.get("Sample Type")) for n, g in zip(gold_names, gold_rows)}) < len(gold_rows)

    def key(r):
        name = str(r["Sample Name"])
        if use_date:
            name = _DATE_SUFFIX.sub("", name)
        return (_skey(name), r.get("Sample Type") if use_type else None,
                _date_key(r.get(DATE_COL)) if use_date else None)

    gold: dict = defaultdict(list)
    pred: dict = defaultdict(list)
    for g in gold_rows:
        gold[key(g)].append(g)
    for p in pred_rows:
        pred[key(p)].append(p)

    coord_ok = coord_n = 0
    cells = {"match": 0, "mismatch": 0, "missing": 0, "extra": 0}
    by_kind = {
        "numeric_match": 0, "numeric_mismatch": 0,
        "censored_match": 0, "censored_mismatch": 0,
        "text_match": 0, "text_mismatch": 0,
        "missing_numeric": 0, "missing_censored": 0, "missing_text": 0,
        "extra_numeric": 0, "extra_censored": 0, "extra_text": 0,
    }
    mismatches = []
    magnitude = 0
    matched_pairs = 0
    duplicate_keys = []

    def compare(g, p):
        nonlocal coord_ok, coord_n, magnitude
        try:
            glat, glon = float(g.get("Latitude")), float(g.get("Longitude"))
            if p.get("Latitude") not in (None, ""):
                coord_n += 1
                if abs(glat - float(p["Latitude"])) <= 1e-3 and abs(glon - float(p["Longitude"])) <= 1e-3:
                    coord_ok += 1
                else:
                    mismatches.append((g["Sample Name"], "coords", f"{glat},{glon}", f"{p['Latitude']},{p['Longitude']}"))
        except (TypeError, ValueError):
            pass
        for comp in schema.compounds:
            gv, pv = _cell(g.get(comp)), _cell(p.get(comp))
            if zero_is_nd and gv and gv[0] == "num" and gv[1] == 0.0:
                gv = ("cen", "0")
            if gv is None and pv is None:
                continue
            if gv is None:
                cells["extra"] += 1
                by_kind[f"extra_{KIND_LABEL[pv[0]]}"] += 1
                continue
            if pv is None:
                cells["missing"] += 1
                by_kind[f"missing_{KIND_LABEL[gv[0]]}"] += 1
                continue
            ok = (gv[0] == pv[0] == "cen") or (
                gv[0] == pv[0] == "num" and abs(gv[1] - pv[1]) <= max(0.02 * abs(gv[1]), 0.005))
            if ok:
                cells["match"] += 1
                by_kind[f"{KIND_LABEL[gv[0]]}_match"] += 1
            else:
                cells["mismatch"] += 1
                kind = gv[0] if gv[0] == pv[0] else "txt"
                by_kind[f"{KIND_LABEL[kind]}_mismatch"] += 1
                mismatches.append((g["Sample Name"], comp, g.get(comp), p.get(comp)))
                if gv[0] == pv[0] == "num" and gv[1] and pv[1] and (
                        abs(pv[1] / gv[1]) >= 100 or abs(pv[1] / gv[1]) <= 0.01):
                    magnitude += 1

    for k, grows in gold.items():
        prows = pred.get(k, [])
        if len(grows) > 1 or len(prows) > 1:
            duplicate_keys.append(str(grows[0].get("Sample Name")))
        n = min(len(grows), len(prows))
        matched_pairs += n
        for i in range(n):
            compare(grows[i], prows[i])

    unmatched_gold = []
    for k, grows in gold.items():
        short = len(grows) - len(pred.get(k, []))
        if short > 0:
            unmatched_gold.extend(g["Sample Name"] for g in grows[-short:])
    unmatched_pred = []
    for k, prows in pred.items():
        short = len(prows) - len(gold.get(k, []))
        if short > 0:
            unmatched_pred.extend(p["Sample Name"] for p in prows[-short:])

    compared = cells["match"] + cells["mismatch"]
    strict_den = compared + cells["missing"]
    return {
        "gold_rows": len(gold_rows), "pred_rows": len(pred_rows), "matched_rows": matched_pairs,
        "other_matrix_rows": len(other_matrix), "other_matrix_types": sorted({str(p.get("Sample Type")) for p in other_matrix}),
        "row_recall": matched_pairs / max(len(gold_rows), 1),
        "coord_accuracy": coord_ok / coord_n if coord_n else None, "coords_compared": coord_n,
        "cells": cells, "cell_breakdown": by_kind, "value_accuracy": cells["match"] / compared if compared else None,
        "strict_accuracy": cells["match"] / strict_den if strict_den else None,
        "cell_coverage": compared / max(strict_den, 1),
        "magnitude_mismatches": magnitude,
        "duplicate_keys": sorted(set(duplicate_keys)),
        "unmatched_gold": unmatched_gold,
        "unmatched_pred": unmatched_pred,
        "mismatches": mismatches,
    }
