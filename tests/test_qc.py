"""Research-QC and gold-score honesty. No lab workbook required."""
from pfas_scraper.qc import qc_records
from pfas_scraper.schema import LabSchema
from pfas_scraper.validate import score

COMPOUNDS = ("PFOS", "PFOA", "PFHxS", "PFHxA", "PFNA")
SCHEMA = LabSchema(columns=(), compounds=COMPOUNDS, alias_index={})


def _row(**kw):
    base = {
        "Article (Author et al YYYY)": "Test et al 2020",
        "Sample Name": "S1",
        "Sample Type": "Surface Water",
        "Latitude": 10.5,
        "Longitude": 20.5,
        "Sampling Year": 2019,
        "Units": "ng/L",
    }
    base.update(kw)
    return base


def _codes(issues):
    return {i["issue"].split(":", 1)[0] for i in issues}


def test_clean_row_has_no_qc_errors():
    issues = qc_records([_row(PFOS=1.2)], COMPOUNDS)
    assert not any(i["level"] == "error" for i in issues)


def test_unit_matrix_conversion_and_impossible():
    issues = qc_records([
        _row(**{"Sample Type": "Sediment or Soil", "Units": "ng/L", "PFOS": 2.0}),
        _row(**{"Sample Name": "S2", "PFOS": 2_000_000}),
    ], COMPOUNDS, provenance=[{
        "Sample Name": "S2", "Compound": "PFOS", "Value": 2_000_000,
        "Raw value": "2", "Raw unit": "ug/L",
    }])
    codes = _codes(issues)
    assert "QC_UNIT_MATRIX" in codes
    assert "QC_IMPOSSIBLE" in codes
    # 2 µg/L must become 2,000 ng/L, not 2,000,000
    assert "QC_UNIT_CONVERSION" in codes


def test_pg_conversion_is_accepted():
    issues = qc_records([_row(PFOS=0.38)], COMPOUNDS, provenance=[{
        "Sample Name": "S1", "Compound": "PFOS", "Value": 0.38,
        "Raw value": "380", "Raw unit": "pg/L",
    }])
    assert "QC_UNIT_CONVERSION" not in _codes(issues)


def test_below_lod_zero_year_blank_and_null_island():
    issues = qc_records(
        [
            _row(PFOS=0.3),
            _row(**{"Sample Name": "Slo", "PFOS": 0.001}),
            _row(**{"Sample Name": "mean", "PFOS": 1}),
            _row(**{"Sample Name": "Field blank", "PFOS": 0}),
            _row(**{"Sample Name": "S0", "Latitude": 0, "Longitude": 0, "PFOS": 1}),
            _row(**{"Sample Name": "future", "Sampling Year": 2025, "PFOS": 1}),
        ],
        COMPOUNDS,
        lods=[{"Compound": "PFOS", "LOD_Limit of Detection": 0.5, "Sample Type": ""}],
    )
    codes = _codes(issues)
    assert {"QC_BELOW_LOD", "QC_LOD_SCALE", "QC_SUMMARY", "QC_BLANK", "QC_ZERO", "QC_NULL_ISLAND", "QC_YEAR"} <= codes


def test_score_reports_omissions_and_thousandfold_errors():
    gold = [_row(PFOS=1.0, PFOA="ND")]
    pred = [_row(PFOS=1000.0)]
    r = score(pred, gold, SCHEMA)
    assert r["value_accuracy"] == 0
    assert r["strict_accuracy"] == 0
    assert r["magnitude_mismatches"] == 1
    assert r["cells"]["missing"] == 1

    full = score([_row(PFOS=1.0, PFOA="ND")], gold, SCHEMA)
    assert full["value_accuracy"] == 1
    assert full["strict_accuracy"] == 1

    omitted = score([_row(PFOS=1.0)], gold, SCHEMA)
    assert omitted["value_accuracy"] == 1
    assert omitted["strict_accuracy"] == 0.5


def test_score_keeps_duplicate_sample_names():
    gold = [_row(PFOS=1.0), _row(PFOS=2.0)]
    pred = [_row(PFOS=1.0), _row(PFOS=2.0)]
    r = score(pred, gold, SCHEMA)
    assert r["gold_rows"] == 2
    assert r["matched_rows"] == 2
    assert r["value_accuracy"] == 1
    assert r["duplicate_keys"] == ["S1"]
