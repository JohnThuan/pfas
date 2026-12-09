"""Accuracy against the lab's own hand-extracted papers (papers_gold.yaml).

These run the real pipeline (ingest -> expand -> normalize -> grounding -> QC
-> score) on saved extractions, so they cost nothing and need no API key.
Every new model run saved in extractions_gold/ is held to the same bar by
test_model_runs_meet_accuracy_bar. Skipped when the lab data is not on disk.
"""
import csv
import json
import re
import shutil
from pathlib import Path

import pytest

from pfas_scraper.cli import main

ROOT = Path(__file__).resolve().parents[1]
GOLD_CFG = ROOT / "papers_gold.yaml"
DATA = ROOT / "data_src" / "Data + Data Sources"
SAVED = ROOT / "extractions"          # earlier real API runs (old prompt)
MODEL_RUNS = ROOT / "extractions_gold"  # new API runs of papers_gold.yaml
FIXTURES = Path(__file__).parent / "fixtures"

MIN_VALUE_ACCURACY = 0.98

pytestmark = pytest.mark.skipif(not (DATA / "Global PFAS Database.xlsx").exists(),
                                reason="lab data folder not on disk")


def _replay(paper: str, extraction: Path, tmp: Path, mutate=None) -> dict:
    if not extraction.exists():   # saved API runs are not in the repo; they exist only where they were made
        pytest.skip(f"saved extraction not on disk: {extraction.name}")
    cache, out = tmp / "cache", tmp / "out"
    cache.mkdir(parents=True, exist_ok=True)
    ext = json.loads(extraction.read_text(encoding="utf-8"))
    if mutate:
        ext = mutate(ext)
    (cache / f"{paper}.json").write_text(json.dumps(ext, ensure_ascii=False), encoding="utf-8")
    main(["run", str(GOLD_CFG), "--paper", paper, "--backend", "cache", "--out", str(out), "--cache", str(cache)])
    main(["score", str(GOLD_CFG), "--out", str(out)])
    main(["audit", "--out", str(out), "--database", str(DATA / "Global PFAS Database.xlsx")])

    def rows(name):
        f = out / name
        return list(csv.DictReader(f.open(encoding="utf-8"))) if f.exists() else []

    return {
        "score": json.loads((out / "validation.json").read_text()).get(paper),
        "issues": rows(f"{paper}_issues.csv"),
        "summary": rows("run_summary.csv")[0],
        "status": rows("research_readiness.csv")[0]["status"],
        "pred": rows(f"{paper}_PFASDATA.csv"),
    }


def _has_issue(r: dict, code: str) -> bool:
    return any(code in i["issue"] for i in r["issues"])


def test_petre_spreadsheet_matches_hand_extraction(tmp_path):
    """14 SI sheets, 560 dated samples: the table-map path must reproduce every hand-copied cell."""
    r = _replay("Petre_et_al_2022", FIXTURES / "Petre_et_al_2022_table_maps.json", tmp_path)
    s = r["score"]
    assert s["matched_rows"] == s["gold_rows"] == 560
    assert s["value_accuracy"] == 1.0
    assert s["strict_accuracy"] >= 0.99      # the rest are "NA" (not analysed) cells in the lab sheet
    assert s["magnitude_mismatches"] == 0
    assert float(r["summary"]["grounding_rate"]) == 1.0
    assert not any(re.search(r"max|mean|median|detection", p["Sample Name"], re.I) for p in r["pred"])


def test_bai_son_values_exact_but_omitted_nondetects_block(tmp_path):
    """Real API run (old prompt): 171/171 values right, but it skipped 495 ND cells 'for brevity'."""
    r = _replay("Bai_and_Son_2021", SAVED / "Bai_and_Son_2021.json", tmp_path)
    s = r["score"]
    assert s["value_accuracy"] == 1.0 and s["cells"]["match"] == 171
    assert s["coord_accuracy"] == 1.0
    assert s["magnitude_mismatches"] == 0
    assert float(r["summary"]["grounding_rate"]) == 1.0
    assert _has_issue(r, "INCOMPLETE_EXTRACTION")
    assert r["status"] == "BLOCKED"


@pytest.mark.parametrize("paper,saved", [("Sharma_et_al_2016", "Sharma_et_al_2016.json"),
                                         ("Petre_et_al_2022", "Ptr_et_al_2022.json")])
def test_missing_si_yields_no_invented_values(tmp_path, paper, saved):
    """Both papers keep per-site values in an SI the model never saw: it must refuse, not guess."""
    r = _replay(paper, SAVED / saved, tmp_path)
    assert r["pred"] == []
    assert any(i["source"] == "model flag" for i in r["issues"])


def test_negative_control_perturbed_values_are_caught(tmp_path):
    """Shift every Bai & Son value by +7%: scoring and grounding must both notice."""
    def shift(ext):
        for m in ext["measurements"]:
            try:
                m["value"] = f"{float(m['value']) * 1.07:.3g}"
            except ValueError:
                pass
        ext["flags"] = []
        return ext

    r = _replay("Bai_and_Son_2021", SAVED / "Bai_and_Son_2021.json", tmp_path, mutate=shift)
    assert r["score"]["value_accuracy"] < 0.2
    assert float(r["summary"]["grounding_rate"]) < 0.5
    assert r["status"] == "BLOCKED"


def _model_runs():
    import yaml
    cfg = yaml.safe_load(GOLD_CFG.read_text())
    return [p["id"] for p in cfg["papers"] if (MODEL_RUNS / f"{p['id']}.json").exists()]


@pytest.mark.parametrize("paper", _model_runs() or [pytest.param(None, marks=pytest.mark.skip(
    reason="no model runs yet: python -m pfas_scraper run papers_gold.yaml --out output_gold --cache extractions_gold"))])
def test_model_runs_meet_accuracy_bar(tmp_path, paper):
    r = _replay(paper, MODEL_RUNS / f"{paper}.json", tmp_path)
    s = r["score"]
    assert s is not None
    if s["value_accuracy"] is None:   # nothing extracted: only acceptable with a stated reason
        assert any(i["level"] in ("review", "error") for i in r["issues"])
        return
    assert s["value_accuracy"] >= MIN_VALUE_ACCURACY, s["mismatches"][:10]
    assert s["magnitude_mismatches"] == 0
    assert not _has_issue(r, "INCOMPLETE_EXTRACTION")
