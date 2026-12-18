"""Regressions found while reviewing PR #1: each case silently lost or misstated a value."""
import threading
import time
from types import SimpleNamespace as NS

import pytest

from pfas_scraper import cli
from pfas_scraper.batch import collect, pending_paper_ids, submit
from pfas_scraper.ingest import Chunk
from pfas_scraper.normalize import to_rows
from pfas_scraper.tables import expand

from .test_normalize import _mini_schema


def _rows(values, lods=(), sites=(), unit="ng/L"):
    meas = [{"sample_name": "A", "sample_type": "Surface Water", "compound": c, "value": v, "unit": unit, "source": "x"}
            for c, v in values.items()]
    return to_rows({"paper": {"year": 2020}, "sites": list(sites), "measurements": meas, "lods": list(lods), "flags": []},
                   _mini_schema(), "T 2020")


def _codes(out):
    return {i["issue"].split(":")[0] for i in out["issues"]}


@pytest.mark.parametrize("name", ["PFOS (linear + branched)", "PFOS (sum of isomers)", "total PFOS isomers",
                                  "L-PFOS + br-PFOS", "PFOS (linear/branched)", "ΣPFOS"])
def test_isomer_totals_fill_the_compound(name):
    assert _rows({name: "4.2"})["rows"][0]["PFOS"] == "4.2"


@pytest.mark.parametrize("name", ["L-PFOS", "br-PFOS", "PFOS (linear)", "branched PFOS", "Weird-PFAS (total)"])
def test_single_isomers_are_still_not_the_total(name):
    assert _mini_schema().canonical_compound(name) is None


def test_sheet_isomer_columns_are_read_and_unknown_ones_reported():
    c = Chunk(source="SI", page=1, text="[sheet: a]\nSite,L-PFOS (ng/L),br-PFOS (ng/L),PFOA (ng/L),HFPO-TA (ng/L)\n"
                                        "S1,1.0,0.5,2.0,3\nS2,1.1,0.4,2.2,4\n")
    tm = {"chunk": c.tag, "header_cells": ["Site"], "sample_name_column": "Site", "layout": "wide",
          "sample_type": "Surface Water", "source": "T"}   # no compound_columns: the schema allows it
    ext, issues = expand({"paper": {"year": 2020}, "table_maps": [tm]}, [c], _mini_schema())
    rows = to_rows(ext, _mini_schema(), "T 2020")["rows"]
    assert [(r["PFOS"], r["PFOA"]) for r in rows] == [(1.5, "2.0"), (1.5, "2.2")]
    assert any(i["issue"].startswith("COLUMNS_SKIPPED") and "HFPO-TA" in i["issue"] for i in issues)


@pytest.mark.parametrize("unit,expected", [("pg", "ND"), ("mg/L", "ND"), ("µg F/L", "ND"),
                                           ("", "<0.5"), (None, "<0.5"), ("not stated", "<0.5"), ("pg/L", "<0.0005")])
def test_limit_is_used_only_in_a_known_unit(unit, expected):
    out = _rows({"PFOA": "ND"}, lods=[{"compound": "PFOA", "lod": "0.5", "unit": unit}])
    assert out["rows"][0]["PFOA"] == expected
    assert ("LIMIT_UNIT_UNKNOWN" in _codes(out)) == (expected == "ND")


@pytest.mark.parametrize("value,lod,loq,expected", [
    ("<LOQ", None, None, "<LOQ"), ("<LOQ", "0.1", None, "<LOQ"), ("<LOQ", "0.1", "0.3", "<0.3"),
    ("ND", "0.1", "0.3", "<0.1"), ("ND", None, "0.3", "<0.3"), ("<MDL", None, None, "<MDL")])
def test_non_detect_is_never_understated(value, lod, loq, expected):
    lods = [{"compound": "PFOA", "lod": lod, "loq": loq, "unit": "ng/L"}] if lod or loq else []
    assert _rows({"PFOA": value}, lods=lods)["rows"][0]["PFOA"] == expected


@pytest.mark.parametrize("dates,expected", [(["05/09/2016", "25/09/2016"], ["9/5/2016", "9/25/2016"]),
                                            (["05/09/2016", "05/25/2016"], ["5/9/2016", "5/25/2016"])])
def test_one_date_format_per_paper(dates, expected):
    sites = [{"sample_name": f"S{i}", "sample_type": "Surface Water", "sample_date": d} for i, d in enumerate(dates)]
    out = _rows({"PFOA": "1"}, sites=sites)
    assert [s["Sample Date (MM/DD/YYY)"] for s in out["sites"]] == expected
    assert not any("could be DD/MM" in i["issue"] for i in out["issues"])


def test_truncated_batch_result_is_resent_with_the_ceiling(tmp_path):
    sent = []

    def results(_):
        tool = NS(type="tool_use", input={"paper": {}})
        msg = NS(content=[tool], model="m", usage=NS(input_tokens=1, output_tokens=1), stop_reason="max_tokens")
        return [NS(custom_id="P", result=NS(type="succeeded", message=msg))]

    client = NS(messages=NS(batches=NS(
        create=lambda requests: sent.append(requests) or NS(id=f"b{len(sent)}"), results=results,
        retrieve=lambda _: NS(processing_status="ended", request_counts=None))))
    items = [("P", [Chunk(source="main", page=1, text="x")])]
    submit(items, tmp_path, "m", 1000, client=client, ceiling=5000)
    assert "cut off" in collect(tmp_path, client=client)[0]
    assert not (tmp_path / "P.json").exists() and not pending_paper_ids(tmp_path)
    submit(items, tmp_path, "m", 1000, client=client, ceiling=5000)
    assert [r[0]["params"]["max_tokens"] for r in sent] == [1000, 5000]
    collect(tmp_path, client=client)   # still cut off at the ceiling: saved, and `run` flags it INCOMPLETE
    assert (tmp_path / "P.json").exists()


def test_parallel_run_writes_the_same_files_in_config_order(tmp_path, monkeypatch):
    ids = [f"P{i}" for i in range(6)]
    (tmp_path / "t.csv").write_text("PFOA 1.5 ng/L at site S1")
    (tmp_path / "c.yaml").write_text("papers:\n" + "".join(f"  - {{id: {i}, main: t.csv}}\n" for i in ids))
    live, peak, lock = [0], [0], threading.Lock()

    class Slow:
        def extract(self, pid, chunks):
            with lock:
                live[0] += 1; peak[0] = max(peak[0], live[0])
            time.sleep(0.05 * (6 - int(pid[1])))   # later papers finish first
            with lock:
                live[0] -= 1
            if pid == "P2":
                raise RuntimeError("boom")   # one bad paper must not stop the others
            return {"paper": {"year": 2020}, "sites": [], "flags": [], "measurements": [
                {"sample_name": pid, "sample_type": "Surface Water", "compound": "PFOA", "value": "1.5", "unit": "ng/L", "source": "main p1"}]}

    monkeypatch.setattr(cli, "load_schema", lambda *_: _mini_schema())
    monkeypatch.setattr(cli, "get_backend", lambda *_: Slow())
    outs = []
    for w in ("1", "4"):
        out = tmp_path / f"out{w}"
        cli.main(["run", str(tmp_path / "c.yaml"), "--out", str(out), "--cache", str(tmp_path / f"cache{w}"), "--workers", w])
        outs.append({f.name: f.read_text() for f in out.glob("*") if f.name != "run_summary.csv"})
        assert peak[0] == int(w)
    assert outs[0] == outs[1] and "P5_PFASDATA.csv" in outs[0] and "P2_PFASDATA.csv" not in outs[0]
