from pfas_scraper.ingest import Chunk
from pfas_scraper.normalize import norm_value
from pfas_scraper.verify import Grounder, ground

CHUNKS = [
    Chunk("main", 2, "Sites: S3(\u22121.278397,36.820902), S4 (-1.279823, 36.825661). PFOS was 1,234 pg/L."),
    Chunk("SI:table.docx", 2, "Table S2\nS1\t0.380\t<0.05\tND\t12.5\nS2\t.42\t7"),
]


def test_value_grounding_statuses():
    g = Grounder(CHUNKS)
    assert g.value("0.38", "SI p2, Table S2") == "cited"        # trailing zero in the paper
    assert g.value("0.42", "SI p2") == "cited"                  # '.42' printed without the 0
    assert g.value("<0.05", "SI p2") == "cited"
    assert g.value("12.5", "main p2") == "elsewhere"            # real, but not on the cited page
    assert g.value("12.6", "SI p2") == "not_found"
    assert g.value("2.5", "SI p2") == "not_found"               # must not match inside 12.5
    assert g.value("234", "main p2") == "not_found"             # must not match inside 1,234
    assert g.value("ND", "SI p2") == "n/a"


def test_coordinates_after_list_comma_and_invented_ones():
    g = Grounder(CHUNKS)
    assert g.coordinate("36.820902", "main p2") == "cited"
    assert g.coordinate("\u22121.278397", "main p2") == "cited"
    assert g.coordinate("36.9", "main p2") == "not_found"


def test_ground_flags_invented_values_and_geocoded_sites():
    ext = {
        "sites": [{"sample_name": "S3", "latitude": "-1.278397", "longitude": "36.820902", "source": "main p2"},
                  {"sample_name": "Nairobi", "latitude": "-1.2921", "longitude": "36.8219", "source": "main p2"}],
        "measurements": [{"sample_name": "S1", "compound": "PFOS", "value": "0.38", "source": "SI p2"},
                         {"sample_name": "S1", "compound": "PFOA", "value": "9.99", "source": "SI p2"}],
    }
    out = ground(ext, CHUNKS)
    assert out["summary"]["values_not_found"] == 1
    assert out["coords"] == {"S3": "cited", "Nairobi": "not_found"}
    codes = {i["issue"].split(":")[0] for i in out["issues"]}
    assert codes == {"QC_UNGROUNDED", "QC_COORD_UNGROUNDED"}


def test_decimal_commas():
    assert norm_value("0,078", 1.0) == ("0.078", None)
    assert norm_value("12,5", 1.0) == ("12.5", None)
    assert norm_value("<0,05", 1.0) == ("<0.05", None)
    assert norm_value("12,345.6", 1.0) == ("12345.6", None)
    assert norm_value("1,234,567", 1.0) == ("1234567", None)
    assert norm_value("1,234", 1.0)[0] is None   # ambiguous: refused, not guessed
