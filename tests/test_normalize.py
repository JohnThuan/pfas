import pytest

from pfas_scraper.normalize import norm_unit, norm_value, parse_coord, parse_date, norm_sample_type, to_rows
from pfas_scraper.schema import DEFAULT_DB, load_schema

needs_lab_db = pytest.mark.skipif(
    not DEFAULT_DB.exists(), reason="needs the lab's Global PFAS Database.xlsx (not in the repo)")


def test_values_and_units():
    _, f = norm_unit("pg/L")
    assert f == 1e-3
    assert norm_value("380", f) == (0.38, None)
    assert norm_value("<50", f) == ("<0.05", None)
    assert norm_value("ND", 1.0) == ("ND", None)
    assert norm_value("n.d.", 1.0) == ("ND", None)
    assert norm_value("<LOQ", 1.0) == ("<LOQ", None)
    assert norm_value("1,234.5", 1.0) == ("1234.5", None)   # printed decimals kept as text
    assert norm_value("", 1.0) == (None, None)
    assert norm_value("abc", 1.0)[1] is not None
    assert norm_unit("ng L⁻¹") == ("ng/L", 1.0)
    assert norm_unit("ng/g dw") == ("ng/g dw", 1.0)        # basis kept (protocol section 4)


def test_coords():
    assert parse_coord("30.752777", "lat") == (30.752777, None)
    assert parse_coord("30°45'10\"N", "lat")[0] == round(30 + 45 / 60 + 10 / 3600, 6)
    assert parse_coord("120°01'30\" W", "lon")[0] == -round(120 + 1 / 60 + 30 / 3600, 6)
    assert parse_coord("N 39.235833", "lat")[0] == 39.235833
    assert parse_coord("-1.274697", "lat")[0] == -1.274697
    assert parse_coord("\u22121.274697", "lat")[0] == -1.274697   # unicode minus
    assert parse_coord("120° 0´ 54¨", "lon")[0] == 120.015          # ´ ¨ marks
    assert parse_coord("121°18.981′", "lon")[0] == round(121 + 18.981 / 60, 6)
    assert parse_coord("95.0", "lat")[0] is None


def test_dates_and_types():
    assert parse_date("2014-04-04")["date"] == "4/4/2014"
    d = parse_date("April 2019")
    assert d["year"] == 2019 and d["month"] == 4 and d["date"] is None
    assert parse_date("2017-2018")["year"] is None
    assert norm_sample_type("river water") == "Surface Water"
    assert norm_sample_type("seawater") == "Ocean_Marine_or_Sea"
    assert norm_sample_type("sediment") == "Sediment or Soil"


@needs_lab_db
def test_join_and_template_columns():
    s = load_schema()
    ext = {
        "paper": {"first_author": "Test", "year": 2020, "sampling_period_text": "April 2019"},
        "sites": [{"sample_name": "S1", "sample_type": "river", "latitude": "10.5", "longitude": "20.5", "source": "x"}],
        "measurements": [
            {"sample_name": "S1", "compound": "PFUA", "value": "500", "unit": "pg/L", "source": "x"},
            {"sample_name": "S1", "compound": "PFOS", "value": "ND", "unit": "ng/L", "source": "x"},
            {"sample_name": "S2", "compound": "PFOA", "value": "1.2", "unit": "ng/L", "source": "x"},
            {"sample_name": "S1", "compound": "Weird-PFAS", "value": "1", "unit": "ng/L", "source": "x"},
        ],
        "flags": [],
    }
    out = to_rows(ext, s, "Test_et_al_2020")
    # template columns first, then Water Body and compounds not in the template (protocol section 2)
    assert list(out["rows"][0].keys()) == list(s.columns) + ["Water Body", "Weird-PFAS"]
    r1 = next(r for r in out["rows"] if r["Sample Name"] == "S1")
    assert r1["PFUnDA"] == 0.5 and r1["PFOS"] == "ND" and r1["Latitude"] == 10.5
    assert r1["Sampling Year"] == 2019 and r1["Sampling Month"] == 4
    kinds = {i["issue"] for i in out["issues"]}
    assert any("no matching site" in k for k in kinds)
    assert any("Weird-PFAS" in k for k in kinds)


@needs_lab_db
def test_lab_vocabulary():
    from pfas_scraper.normalize import norm_method
    assert norm_method("EPA Method 1633") == "EPA 1633"
    assert norm_method("USEPA 537.1 with SPE") == "EPA 537.1"
    assert norm_method("SPE + LC-MS/MS") == "Unnamed_SPE_LCMS_MS"
    assert norm_method(None) == "Undisclosed"
    assert norm_sample_type("drinking water") == "Tap Water"
    assert norm_sample_type("WWTP effluent") == "Waste Water Effluent"
    assert norm_sample_type("groundwater well") == "Ground Water"


@needs_lab_db
def test_lods_and_overview():
    s = load_schema()
    ext = {"paper": {"first_author": "T", "year": 2020, "analysis_method": "EPA 1633", "country": "Vietnam"},
           "sites": [{"sample_name": "S1", "sample_type": "river", "latitude": "10.5", "longitude": "106.5", "source": "x"}],
           "measurements": [{"sample_name": "S1", "compound": "PFOA", "value": "2.5", "unit": "ng/L", "source": "x"}],
           "lods": [{"compound": "PFUA", "lod": "50", "loq": "150", "unit": "pg/L", "source": "Table S3"},
                    {"compound": "NotAPFAS", "lod": "1", "unit": "ng/L", "source": "x"}],
           "flags": []}
    out = to_rows(ext, s, "T_et_al_2020")
    assert out["rows"][0]["Analysis Method"] == "EPA 1633"
    assert len(out["lods"]) == 1
    l = out["lods"][0]
    assert l["Compound"] == "PFUnDA" and l["LOD_Limit of Detection"] == 0.05 and l["LOQ_Limit of Quantification"] == 0.15
    assert out["overview"]["country"] == "Vietnam"


def test_methods_and_sample_types_international():
    from pfas_scraper.normalize import norm_method, norm_sample_type
    assert norm_method("USEPA 537.1 with SPE") == "EPA 537.1"
    assert norm_method("DIN EN ISO 21675:2019") == "ISO 21675"
    assert norm_method("NF EN 17892") == "EN 17892"
    assert norm_method("according to DIN 38407-42 (2011)") == "DIN 38407-42"
    assert norm_method("ASTM D7979-20") == "ASTM D7979"
    assert norm_method("HPLC–MS/MS after WAX cartridge") == "Unnamed_SPE_LCMS_MS"
    assert norm_method("samples were collected in HDPE bottles") == "Undisclosed"
    assert norm_sample_type("estuarine water") == "Ocean_Marine_or_Sea"
    assert norm_sample_type("surface sediment") == "Sediment or Soil"
    assert norm_sample_type("fish pond water") == "Surface Water"
    assert norm_sample_type("river water below WWTP effluent") == "Surface Water"
    assert norm_sample_type("seasonal river water") == "Surface Water"


def test_protocol_values_units_dates():
    # section 3: printed decimals, ">x", no space after "<"
    assert norm_value("0.380", 1.0) == ("0.380", None)
    assert norm_value(">250", 1.0) == (">250", None)
    assert norm_value("< 0.8", 1.0) == ("<0.8", None)
    assert norm_value("0", 1.0) == ("0", None)
    # section 4: basis kept, converted to ng/g
    assert norm_unit("pg/g dw") == ("ng/g dw", 1e-3)
    assert norm_unit("ng g-1 ww") == ("ng/g ww", 1.0)
    assert norm_unit("ng/g (dry weight)") == ("ng/g dw", 1.0)
    assert norm_unit("ng/g") == ("ng/g", 1.0)
    # section 7: decimals as printed, not rounded
    assert parse_coord("30.75277712", "lat") == (30.75277712, None)
    # section 8: DD/MM detected, ambiguous dates flagged
    d = parse_date("25/09/2016")
    assert d["month"] == 9 and d["date"] == "9/25/2016" and "DD/MM" in d["note"]
    assert "could be DD/MM" in parse_date("05/09/2016")["note"]
    # section 5: effluent / influent
    assert norm_sample_type("raw sewage") == "Waste Water Influent"
    assert norm_sample_type("WWTP influent") == "Waste Water Influent"
    assert norm_sample_type("wastewater") == "Waste Water (Unsepecified)"


def _mini_schema():
    from pfas_scraper.schema import LabSchema, META_COLS, TRAILING_COLS, _EXTRA_ALIASES, _key
    comps = ["PFOS", "PFOA", "PFHxS", "PFUnDA", "GenX", "6:2 FTS", "9-Cl-PF3ONS", "NMeFOSA", "PFMOPrA"]
    idx = {_key(c): c for c in comps}
    for t, al in _EXTRA_ALIASES.items():
        if t in comps:
            for a in al:
                idx.setdefault(_key(a), t)
    return LabSchema(tuple(META_COLS + comps + TRAILING_COLS), tuple(comps), idx)


def test_protocol_join_rules():
    s = _mini_schema()
    assert s.canonical_compound("6:2 FTSA") == "6:2 FTS"
    assert s.canonical_compound("F-53B (major)") == "9-Cl-PF3ONS"
    assert s.canonical_compound("PFMPA") == "PFMOPrA"
    assert s.canonical_compound("MeFOSA") == "NMeFOSA"
    assert s.canonical_compound("L-PFOS") is None and s.canonical_compound("PFOS (linear)") is None
    ext = {
        "paper": {"first_author": "T", "year": 2020, "sampling_period_text": "April 2019", "country": "China"},
        "sites": [{"sample_name": "S1", "sample_type": "river", "latitude": "30.1", "longitude": "120.2", "source": "x"},
                  {"sample_name": "D1", "sample_type": "sediment", "latitude": "30.1", "longitude": "120.2", "source": "x"}],
        "measurements": [
            {"sample_name": "S1", "sample_type": "river", "compound": "L-PFOS", "value": "1.20", "unit": "ng/L", "source": "x"},
            {"sample_name": "S1", "sample_type": "river", "compound": "br-PFOS", "value": "0.30", "unit": "ng/L", "source": "x"},
            {"sample_name": "S1", "sample_type": "river", "compound": "PFOA", "value": "ND", "unit": "ng/L", "source": "x"},
            {"sample_name": "S1", "sample_type": "river", "compound": "HFPO-TA", "value": "n.d.", "unit": "ng/L", "source": "x"},
            {"sample_name": "D1", "sample_type": "sediment", "compound": "PFOA", "value": "ND", "unit": "ng/g dw", "source": "x"},
        ],
        "lods": [{"compound": "PFOA", "lod": "0.05", "unit": "ng/L", "sample_type": "surface water", "source": "T S1"},
                 {"compound": "PFOA", "lod": "20", "unit": "pg/g dw", "sample_type": "sediment", "source": "T S1"}],
        "flags": [],
    }
    out = to_rows(ext, s, "T et al 2020")
    w = next(r for r in out["rows"] if r["Sample Name"] == "S1")
    d = next(r for r in out["rows"] if r["Sample Name"] == "D1")
    assert w["Article (Author et al YYYY)"] == "T_et_al_2020"
    assert w["PFOS"] == 1.5 and w["L-PFOS"] == "1.20"            # isomer sum, isomers kept as extras
    assert w["PFOA"] == "<0.05" and d["PFOA"] == "<0.02"          # limit per matrix, converted
    assert d["Units"] == "ng/g dw"
    assert w["HFPO-TA"] == "ND"                                    # extra compound, no limit
    assert out["columns"][-3:] == ["L-PFOS", "br-PFOS", "HFPO-TA"]
    codes = {i["issue"].split(":")[0] for i in out["issues"]}
    assert {"GCJ02", "ISOMERS"} <= codes
    assert norm_value("(0.017)", 1.0) == ("0.017", None)          # bracketed = detected below LOQ

    lim = next(l for l in out["lods"] if l["Sample Type"] == "Sediment or Soil")
    assert lim["LOD as reported"] == "20" and lim["Unit as reported"] == "pg/g dw"


def test_score_matches_site_prefixes_and_gold_matrices():
    from pfas_scraper.validate import score
    s = _mini_schema()
    gold = [{"Sample Name": "Site 1", "Sample Type": "Surface Water", "PFOA": 1.2},
            {"Sample Name": "Site 8X", "Sample Type": "Surface Water", "PFOA": "<0.05"}]
    pred = [{"Sample Name": "1", "Sample Type": "Surface Water", "PFOA": "1.2"},
            {"Sample Name": "8X", "Sample Type": "Surface Water", "PFOA": "<0.05"},
            {"Sample Name": "1", "Sample Type": "Sediment or Soil", "PFOA": "0.3"}]
    r = score(pred, gold, s)
    assert r["matched_rows"] == 2 and r["value_accuracy"] == 1.0
    assert r["other_matrix_rows"] == 1


def test_isomer_totals_with_censored_parts():
    s = _mini_schema()
    cases = {"A": ("2.0", "<0.01", 2.0), "B": ("<0.05", "<0.01", "<0.06"), "C": ("1", "0.5", 1.5), "D": ("1", None, None)}
    meas = []
    for name, (lin, br, _) in cases.items():
        meas.append({"sample_name": name, "sample_type": "river", "compound": "n-PFHxS", "value": lin, "unit": "ng/L", "source": "x"})
        if br is not None:
            meas.append({"sample_name": name, "sample_type": "river", "compound": "br-PFHxS", "value": br, "unit": "ng/L", "source": "x"})
    out = to_rows({"paper": {"year": 2020}, "sites": [], "measurements": meas, "flags": []}, s, "T 2020")
    got = {r["Sample Name"]: r["PFHxS"] for r in out["rows"]}
    assert got == {k: v[2] for k, v in cases.items()}


def test_water_quality_kept_with_pfas_row():
    from pfas_scraper.tables import expand
    s = _mini_schema()
    ext = {"paper": {"year": 2022}, "sites": [], "measurements": [], "flags": [],
           "value_tables": [{"source": "T1", "unit": "ng/L", "sample_type": "river",
                             "compounds": ["PFOA", "pH", "TOC (mg/L)", "Temperature (°C)"],
                             "rows": [{"sample_name": "S1", "values": ["2.81", "7.6", "3.2", "18.5"]}]}]}
    ext, _ = expand(ext, [], s)
    out = to_rows(ext, s, "T 2022")
    r = out["rows"][0]
    assert (r["PFOA"], r["pH"], r["TOC (mg/L)"], r["Temperature (°C)"], r["Units"]) == ("2.81", "7.6", "3.2", "18.5", "ng/L")


def test_other_ways_papers_print_values():
    for raw, want in {"NF": "ND", "n.f.": "ND", "b.d.": "ND", "<MLOD": "<MLOD", "n.q.": "<LOQ", "BQL": "<LOQ", "1.20 ± 0.3": "1.20",
                      "0.38*": "0.38", "ND*": "ND"}.items():
        assert norm_value(raw, 1.0) == (want, None), raw
