import csv
import json

from pfas_scraper.build import build
from pfas_scraper.discover import abstract_text, screen
from pfas_scraper.schema import LabSchema

ABS = "Surface water samples were collected at 20 sites; concentrations and spatial distribution of PFOS and PFOA."


def test_screen_keeps_field_studies_and_drops_the_rest():
    assert screen("EOF and target PFAS analysis in surface waters affected by sewage effluents", ABS)[0] == "include"
    assert screen("Legacy and emerging PFAS in the Bohai Sea and its inflow rivers", ABS)[0] == "include"
    assert screen("A Critical Review on PFAS Removal from Water", ABS)[0] == "exclude"
    assert screen("Amyloid fibril-based membranes for PFAS removal from water", ABS)[0] == "exclude"
    assert screen("PFAS in human milk from Sweden and China", ABS)[0] == "exclude"
    assert screen("An MIP-Based PFAS Sensor on Plastic Optical Fibers", ABS)[0] == "exclude"
    # removal paper that also reports occurrence: kept for a human to decide
    assert screen("PFAS in drinking water systems: occurrence and removal assessment", ABS)[0] == "maybe"
    # PFAS named only in the abstract
    assert screen("Screening of organic micropollutants in raw and drinking water", "")[0] == "maybe"
    assert screen("Screening of organic micropollutants in raw water", "pesticides only in rivers")[0] == "exclude"
    assert screen("Distribution of perfluorinated compounds in surface seawaters between Asia and Antarctica", "")[0] \
        == "include"
    assert screen("Levels of Perfluorinated Compounds in Food and Dietary Intake of PFOS", ABS)[0] == "exclude"
    assert screen("Concentrations of PFAS in paired tap water and blood samples", ABS)[0] == "maybe"
    assert screen("PFAS Affect Inflammation in Lung Cells and Tissues", ABS)[0] == "exclude"
    # both were queued by the live run before these rules existed
    assert screen("Half-lives of PFOS, PFHxS and PFOA after end of exposure to contaminated drinking water",
                  ABS)[0] != "include"
    assert screen("Occurrence of PFAS in source water and their treatment in drinking water", ABS,
                  journal="Critical Reviews in Environmental Science and Technology")[0] == "exclude"


def test_abstract_reconstruction():
    assert abstract_text({"PFAS": [0], "in": [1], "rivers": [2]}) == "PFAS in rivers"


COMPOUNDS = ("PFOS", "PFOA")
SCHEMA = LabSchema(
    columns=("Article (Author et al YYYY)", "Sample Name", "Sample Type", "Latitude", "Longitude",
             "Sampling Year", "Sampling Month", "Sample Date (MM/DD/YYY)", "Analysis Method", "Units") + COMPOUNDS,
    compounds=COMPOUNDS, alias_index={})


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _paper(out, pid, rows, prov, year=2020):
    _write(out / f"{pid}_PFASDATA.csv", rows)
    _write(out / f"{pid}_provenance.csv", prov)
    _write(out / f"{pid}_issues.csv", [{"level": "info", "sample": "*", "issue": "ok", "source": ""}])


def _row(article, name, lat, lon, pfos, pfoa, year="2019"):
    return {"Article (Author et al YYYY)": article, "Sample Name": name, "Sample Type": "Surface Water",
            "Latitude": lat, "Longitude": lon, "Sampling Year": year, "Sampling Month": "4",
            "Sample Date (MM/DD/YYY)": "4/2/2019", "Analysis Method": "EPA 1633", "Units": "ng/L",
            "PFOS": pfos, "PFOA": pfoa}


def _prov(name, comp, value, grounded="cited"):
    return {"Sample Name": name, "Sample Type": "Surface Water", "Compound": comp, "Value": value,
            "Raw compound": comp, "Raw value": value, "Raw unit": "ng/L", "Source": "SI p2, Table S2",
            "Grounded": grounded}


def test_build_dedupes_censoring_and_exclusions(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    _paper(out, "A_et_al_2020",
           [_row("A_et_al_2020", "S1", 10.5, 20.5, 1.2, "<0.05"),
            _row("A_et_al_2020", "S2", "", "", 3.0, "ND"),
            _row("A_et_al_2020", "Field blank", 11.0, 21.0, 0.5, 1.0)],
           [_prov("S1", "PFOS", 1.2), _prov("S1", "PFOA", "<0.05"), _prov("S2", "PFOS", 3.0),
            _prov("S2", "PFOA", "ND"), _prov("Field blank", "PFOS", 0.5), _prov("Field blank", "PFOA", 1.0)])
    # a later paper re-reporting S1 with identical values
    _paper(out, "B_et_al_2022", [_row("B_et_al_2022", "Site 1", 10.5001, 20.5001, 1.2, "<0.05")],
           [_prov("Site 1", "PFOS", 1.2), _prov("Site 1", "PFOA", "<0.05")])
    card = build([out], SCHEMA, tmp_path / "ds")
    assert card["samples"] == 1
    reasons = {r["sample"]: r["reason"] for r in csv.DictReader(open(tmp_path / "ds" / "excluded_rows.csv",
                                                                         encoding="utf-8"))}
    assert reasons["S2"] == "no coordinates"
    assert "QC_BLANK" in reasons["Field blank"]
    assert reasons["Site 1"].startswith("duplicate of A_et_al_2020/S1")
    long_rows = list(csv.DictReader(open(tmp_path / "ds" / "GLOBAL_PFAS_long.csv", encoding="utf-8")))
    pfoa = next(r for r in long_rows if r["compound"] == "PFOA")
    assert pfoa["censored"] == "True" and pfoa["censor_limit"] == "0.05" and pfoa["value"] == ""
    assert json.loads((tmp_path / "ds" / "dataset_card.json").read_text())["detected_measurements"] == 1
