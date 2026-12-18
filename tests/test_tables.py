import pytest

from pfas_scraper.extract import _preview
from pfas_scraper.ingest import Chunk, _xml_text
from pfas_scraper.schema import DEFAULT_DB, load_schema
from pfas_scraper.tables import expand
from pfas_scraper.verify import ground

needs_lab_db = pytest.mark.skipif(not DEFAULT_DB.exists(), reason="lab database not on disk")

WIDE = """[sheet: Table S3]
Table S3. PFAS in river water,,,,
Site,Date,Lat,Lon,PFOA (ng/L),PFOS (ng/L),PFOS Load (g/d),Σ PFAS (ng/L)
R1,2019-06-10 00:00:00,34.40,-78.29,1.2,63,5.1,64.2
R1,2019-06-17 00:00:00,34.40,-78.29,0,ND,0,0
R2,2019-06-10 00:00:00,34.50,-78.10,NA,2.5,0.4,2.5
mean,,,,0.6,32.7,,
"""
LONG = """[sheet: data]
station,analyte,result,unit
W-1,PFOA,0.8,ng/L
W-1,PFHxS,<0.5,ng/L
W-2,PFOA,12,ng/L
"""


def _chunks():
    return [Chunk("main", 1, "text"), Chunk("SI:si.xlsx", 1, WIDE), Chunk("SI:si.xlsx", 2, LONG)]


@needs_lab_db
def test_wide_table_map_reads_every_cell_and_skips_summaries():
    tm = {"chunk": "SI:si.xlsx p1", "header_cells": ["Site", "PFOA (ng/L)"], "layout": "wide",
          "sample_name_column": "Site", "date_column": "Date", "latitude_column": "Lat",
          "longitude_column": "Lon", "sample_type": "Surface Water", "zero_means": "non-detect", "source": "Table S3"}
    ext, issues = expand({"sites": [], "measurements": [], "table_maps": [tm]}, _chunks(), load_schema())
    vals = {(m["sample_name"], m["compound"]): m["value"] for m in ext["measurements"]}
    assert vals == {("R1_2019-06-10", "PFOA"): "1.2", ("R1_2019-06-10", "PFOS"): "63",
                    ("R1_2019-06-17", "PFOA"): "ND", ("R1_2019-06-17", "PFOS"): "ND",
                    ("R2", "PFOA"): "NA", ("R2", "PFOS"): "2.5"}   # load and Σ columns ignored
    assert {s["sample_name"]: s["latitude"] for s in ext["sites"]}["R2"] == "34.50"
    assert {s["sample_name"]: s["sample_date"] for s in ext["sites"]}["R1_2019-06-17"] == "2019-06-17"
    assert all(m["unit"] == "ng/L" for m in ext["measurements"])
    g = ground(ext, _chunks())
    assert g["summary"]["values_not_found"] == 0   # integers after CSV commas still ground


@needs_lab_db
def test_long_table_map_and_fixed_site_coordinates():
    tm = {"chunk": "SI:si.xlsx p2", "header_cells": ["station", "analyte"], "layout": "long",
          "sample_name_column": "station", "compound_column": "analyte", "value_column": "result",
          "unit_column": "unit", "sample_type": "Ground Water", "source": "SI data"}
    ext, _ = expand({"sites": [], "measurements": [], "table_maps": [tm]}, _chunks(), load_schema())
    assert [(m["sample_name"], m["compound"], m["value"]) for m in ext["measurements"]] == [
        ("W-1", "PFOA", "0.8"), ("W-1", "PFHxS", "<0.5"), ("W-2", "PFOA", "12")]


@needs_lab_db
def test_broken_table_map_is_an_error_not_silence():
    tm = {"chunk": "SI:si.xlsx p1", "header_cells": ["Station", "PFNA"], "layout": "wide",
          "sample_name_column": "Station", "source": "Table S3"}
    ext, issues = expand({"sites": [], "measurements": [], "table_maps": [tm]}, _chunks(), load_schema())
    assert ext["measurements"] == []
    assert any("TABLE_MAP_FAILED" in i["issue"] and i["level"] == "error" for i in issues)


@needs_lab_db
def test_non_detects_expand_without_duplicating_measurements():
    ext = {"sites": [], "measurements": [{"sample_name": "S1", "compound": "PFOA", "value": "0.4", "unit": "ng/L",
                                          "source": "SI p2"}],
           "non_detects": [{"sample_name": "S1", "compounds": ["PFOA", "PFBS", "PFNA"], "value": "ND",
                            "unit": "ng/L", "source": "SI p2"}]}
    out, _ = expand(ext, _chunks(), load_schema())
    assert sorted((m["compound"], m["value"]) for m in out["measurements"]) == [
        ("PFBS", "ND"), ("PFNA", "ND"), ("PFOA", "0.4")]


def test_large_sheet_preview_keeps_header_and_footnotes():
    rows = "\n".join(f"{i},{i * 0.1}" for i in range(200))
    text = f"[sheet: big]\nDate,PFOA (ng/L)\n{rows}\nNote: ND = 0"
    p = _preview(text)
    assert p.startswith("[sheet: big]\nDate,PFOA (ng/L)")
    assert "Note: ND = 0" in p and "rows not shown" in p
    assert len(p) < len(text) / 2


def test_europe_pmc_tables_keep_columns():
    xml = "<article><body><p>Intro</p><table><tr><th>Site</th><th>PFOA</th></tr>" \
          "<tr><td>R1</td><td>0.38</td></tr></table></body><back><ref-list>refs</ref-list></back></article>"
    txt = "".join(_xml_text(xml))
    assert "R1\t0.38" in txt and "refs" not in txt


def test_value_tables_expand_to_measurements():
    from pfas_scraper.tables import expand
    ext = {"sites": [], "measurements": [], "flags": [],
           "value_tables": [{"source": "Table 2", "unit": "ng/L", "sample_type": "river water",
                             "compounds": ["PFOA", "PFOS", "PFBS"],
                             "rows": [{"sample_name": "S1", "values": ["0.380", "ND", "-"]},
                                      {"sample_name": "S2", "values": ["1.2", "<0.05"]}]}]}
    out, issues = expand(ext, [], None)
    got = {(m["sample_name"], m["compound"]): m["value"] for m in out["measurements"]}
    assert got == {("S1", "PFOA"): "0.380", ("S1", "PFOS"): "ND"}          # "-" = not analysed
    assert any("VALUE_TABLE_ROW" in i["issue"] and i["sample"] == "S2" for i in issues)


def test_elsevier_table_rows_and_blank_cells_survive():
    xml = ("<full><xocs:meta>junk 9.99</xocs:meta><ce:abstract><ce:para>abs</ce:para></ce:abstract><ce:floats><ce:table><ce:label>Table 1</ce:label>"
           "<tgroup><row><entry>Site</entry><entry>PFOA</entry><entry>PFOS</entry></row>"
           "<row><entry><ce:para>R1</ce:para></entry><entry/><entry>&lt;0.05</entry></row></tgroup></ce:table></ce:floats></full>")
    parts = _xml_text(xml)
    assert "junk" not in "".join(parts)
    assert "Site\tPFOA\tPFOS\nR1\t\t<0.05" in parts[-1]


def test_docx_tables_keep_caption_blank_cells_and_split_without_a_period(tmp_path):
    import docx
    from pfas_scraper.ingest import _docx_sections
    d = docx.Document()
    for cap in ("Table S1 Concentrations in water", "Table S2 Concentrations in sediment"):   # no "." after the number
        d.add_paragraph(cap)
        t = d.add_table(rows=200, cols=3)
        for r in t.rows:
            for c, v in zip(r.cells, ("Site 1", "", "0.380 ng/L PFOA")):
                c.text = v
    d.save(tmp_path / "si.docx")
    parts = [p for p in _docx_sections(tmp_path / "si.docx", max_chars=4000) if p.strip()]
    assert [p.split("\n")[0] for p in parts] == ["Table S1 Concentrations in water", "Table S2 Concentrations in sediment"]
    assert "Site 1\t\t0.380 ng/L PFOA" in parts[1]
