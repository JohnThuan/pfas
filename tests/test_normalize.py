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
    assert norm_value("1,234.5", 1.0) == (1234.5, None)
    assert norm_value("", 1.0) == (None, None)
    assert norm_value("abc", 1.0)[1] is not None
    assert norm_unit("ng L⁻¹") == ("ng/L", 1.0)
    assert norm_unit("ng/g dw") == ("ng/g", 1.0)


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
    assert list(out["rows"][0].keys()) == list(s.columns)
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
    assert norm_sample_type("WWTP effluent") == "Waste Water (Unsepecified)"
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
