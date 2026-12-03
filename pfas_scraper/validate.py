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
from pathlib import Path

import openpyxl

from .schema import LabSchema

CENSORED = re.compile(r"^(nd|nf|n\.d\.?|bdl|<.*|not detected)$", re.I)
KIND_LABEL = {"num": "numeric", "cen": "censored", "txt": "text"}


def _skey(name) -> str:
    return re.sub(r"[\s_\-()\[\]]+", "", str(name)).upper()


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
        out.append(d)
    return out


def score(pred_rows: list[dict], gold_rows: list[dict], schema: LabSchema,
          zero_is_nd: bool = False) -> dict:
    gold_names = [_skey(g["Sample Name"]) for g in gold_rows]
    use_type = len(set(gold_names)) < len(gold_names)

    def key(r):
        return (_skey(r["Sample Name"]), r.get("Sample Type") if use_type else None)

    gold = {key(g): g for g in gold_rows}
    pred = {key(p): p for p in pred_rows}
    matched = [k for k in gold if k in pred]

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
    for k in matched:
        g, p = gold[k], pred[k]
        try:
            glat, glon = float(g.get("Latitude")), float(g.get("Longitude"))
            if p.get("Latitude") is not None:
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

    compared = cells["match"] + cells["mismatch"]
    return {
        "gold_rows": len(gold), "pred_rows": len(pred), "matched_rows": len(matched),
        "row_recall": len(matched) / max(len(gold), 1),
        "coord_accuracy": coord_ok / coord_n if coord_n else None, "coords_compared": coord_n,
        "cells": cells, "cell_breakdown": by_kind, "value_accuracy": cells["match"] / compared if compared else None,
        "cell_coverage": compared / max(compared + cells["missing"], 1),
        "unmatched_gold": sorted(g["Sample Name"] for k, g in gold.items() if k not in pred),
        "unmatched_pred": sorted(p["Sample Name"] for k, p in pred.items() if k not in gold),
        "mismatches": mismatches,
    }
