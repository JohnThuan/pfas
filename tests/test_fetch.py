"""Offline tests for the fetch stage: fake HTTP, real link parsing, real TO DO sheet."""
import io
import json
import zipfile
from pathlib import Path

import pytest
import requests

from pfas_scraper.fetch import Fetcher, find_links, load_todo, norm_doi, paper_id, write_manifest
from pfas_scraper.fetch import FULLTEXT_XML
from pfas_scraper.schema import DEFAULT_DB

PDF = b"%PDF-1.4 fake pdf bytes"


def _resp(url, status=200, ctype="application/pdf", body=b""):
    r = requests.Response()
    r.status_code, r.url = status, url
    r.headers["content-type"] = ctype
    r._content = body if isinstance(body, bytes) else body.encode()
    r.raw = io.BytesIO(r._content)
    return r


class FakeSession(requests.Session):
    def __init__(self, routes):
        super().__init__()
        self.routes, self.calls = routes, []

    def get(self, url, **kw):
        self.calls.append(url)
        for prefix, resp in self.routes.items():
            if url.startswith(prefix):
                return resp(url) if callable(resp) else resp
        return _resp(url, 404, "text/plain", b"nope")


def test_norm_doi_and_ids():
    assert norm_doi("https://doi.org/10.1016/j.chemosphere.2019.05.162") == "10.1016/j.chemosphere.2019.05.162"
    assert norm_doi("http://dx.doi.org/10.1016/j.scitotenv.2017.06.146.") == "10.1016/j.scitotenv.2017.06.146"
    assert norm_doi("doi: 10.3390/ijerph19158980") == "10.3390/ijerph19158980"
    assert norm_doi("not a doi") is None
    assert paper_id("Lingyi Meng", 2021, "x") == "Meng_et_al_2021"


def test_find_links_publishers():
    sd = """<meta name="citation_pdf_url" content="https://www.sciencedirect.com/science/article/pii/S0045/pdfft">
    <a href="https://ars.els-cdn.com/content/image/1-s2.0-S0045653519310306-mmc1.docx">Download : Download Word document (120KB)</a>
    <a href="https://ars.els-cdn.com/content/image/1-s2.0-S0045653519310306-gr1.jpg">Fig 1</a>"""
    mdpi = """<a href="/1660-4601/19/15/8980/pdf?version=1659">Download PDF</a>
    <a href="https://www.mdpi.com/1660-4601/19/15/8980/s1">Supplementary File 1</a>"""
    acs = """<a href="/doi/suppl/10.1021/acs.est.0c01234/suppl_file/es0c01234_si_001.pdf">es0c01234_si_001.pdf (1.2 MB)</a>"""
    spr = """<a href="https://static-content.springer.com/esm/art%3A10.1007%2Fs00244-022-00922-x/MediaObjects/244_2022_922_MOESM1_ESM.xlsx">ESM 1</a>
    <a href="https://zenodo.org/records/12345">dataset</a><a href="mailto:x@y.z">mail</a>"""
    l = find_links(sd, "https://www.sciencedirect.com/science/article/pii/S0045")
    assert l["pdf"] and any(u.endswith("mmc1.docx") for u in l["si"]) and not any("gr1" in u for u in l["si"])
    l = find_links(mdpi, "https://www.mdpi.com/1660-4601/19/15/8980")
    assert any(u.endswith("/s1") for u in l["si"])
    l = find_links(acs, "https://pubs.acs.org/doi/10.1021/acs.est.0c01234")
    assert l["si"][0].startswith("https://pubs.acs.org/doi/suppl/")
    l = find_links(spr, "https://link.springer.com/article/10.1007/s00244-022-00922-x")
    assert any("MOESM1" in u for u in l["si"]) and l["data_repos"] == ["https://zenodo.org/records/12345"]


@pytest.mark.skipif(not DEFAULT_DB.exists(), reason="needs the lab's Global PFAS Database.xlsx (not in the repo)")
def test_load_real_todo_sheet():
    items = load_todo(DEFAULT_DB, regions=["Asia", "Africa", "South America"])
    assert len(items) > 200
    assert all(i["doi"].startswith("10.") for i in items)
    assert not any(i["notes"].lower().startswith("complet") for i in items)


def _zip(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, data in files.items():
            z.writestr(n, data)
    return b.getvalue()


def test_fetch_end_to_end(tmp_path):
    doi = "10.3390/ijerph19158980"
    work = {"title": "PFAS in Nairobi River", "publication_year": 2022,
            "authorships": [{"author": {"display_name": "Jane Ochieng"}}],
            "open_access": {"oa_status": "gold"},
            "primary_location": {"landing_page_url": "https://www.mdpi.com/1660-4601/19/15/8980"},
            "best_oa_location": {"pdf_url": "https://www.mdpi.com/1660-4601/19/15/8980/pdf"}, "locations": []}
    landing = """<a href="/1660-4601/19/15/8980/s1">Supplementary Materials</a>
                 <a href="https://figshare.com/articles/1">data</a>"""
    routes = {
        "https://api.openalex.org/works/": _resp("", 200, "application/json", json.dumps(work)),
        "https://api.unpaywall.org/": _resp("", 200, "application/json", json.dumps({"best_oa_location": None})),
        "https://www.mdpi.com/1660-4601/19/15/8980/pdf": _resp("", 200, "application/pdf", PDF),
        "https://www.mdpi.com/1660-4601/19/15/8980/s1": _resp("", 200, "application/zip",
                                                             _zip({"tables/Table S1.xlsx": b"xlsx", "../../evil.docx": b"d"})),
        "https://www.mdpi.com/1660-4601/19/15/8980": lambda u: _resp(u, 200, "text/html", landing),
    }
    f = Fetcher(tmp_path, email="lab@example.edu", session=FakeSession(routes), delay=0)
    r = f.fetch({"doi": doi, "continent": "Africa", "country": "Kenya"})
    assert r.status == "ready", r.notes
    assert r.paper_id == "Ochieng_et_al_2022"
    assert Path(r.pdf_path).read_bytes().startswith(b"%PDF")
    names = sorted(Path(p).name for p in r.si_paths)
    assert names == ["s1__Table S1.xlsx", "s1__evil.docx"]          # zip flattened, no traversal
    assert all(Path(p).parent == tmp_path / r.paper_id / "si" for p in r.si_paths)
    assert r.data_repo_links == ["https://figshare.com/articles/1"]

    write_manifest([r], tmp_path)
    assert (tmp_path / "fetch_manifest.csv").read_text().count("ready") == 1
    assert "Ochieng_et_al_2022" in (tmp_path / "papers_auto.yaml").read_text()


def test_fetch_paywalled_elsevier_without_key(tmp_path):
    doi = "10.1016/j.chemosphere.2019.05.162"
    work = {"title": "South China Sea PFAS", "publication_year": 2019,
            "authorships": [{"author": {"display_name": "Wei Li"}}], "open_access": {"oa_status": "closed"},
            "primary_location": {"landing_page_url": "https://www.sciencedirect.com/science/article/pii/S1"},
            "best_oa_location": None, "locations": []}
    routes = {
        "https://api.openalex.org/works/": _resp("", 200, "application/json", json.dumps(work)),
        "https://www.sciencedirect.com/": _resp("", 403, "text/html", "<html>Are you a robot?</html>"),
    }
    f = Fetcher(tmp_path, email=None, elsevier_key=None, session=FakeSession(routes), delay=0)
    f.email = None
    r = f.fetch({"doi": doi})
    assert r.status == "blocked"
    joined = " ".join(r.notes)
    assert "ELSEVIER_API_KEY" in joined and "landing page HTTP 403" in joined


def test_pmcid_normalizes_openalex_urls():
    assert Fetcher.pmcid({"ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6997942/"}}) == "PMC6997942"
    assert Fetcher.pmcid({"ids": {"pmcid": "PMC12846284"}}) == "PMC12846284"
    assert Fetcher.pmcid({"ids": {}}) is None


def test_unzip_nested_mdpi_style(tmp_path):
    inner = _zip({"Table S1.xlsx": b"sheet"})
    outer = _zip({"toxics-s001.zip": inner, "figure.gif": b"gif"})
    zpath = tmp_path / "outer.zip"
    zpath.write_bytes(outer)
    f = Fetcher(tmp_path, delay=0)
    names = sorted(p.name for p in f._unzip(zpath))
    assert any("Table S1.xlsx" in n for n in names)
    assert not any(n.endswith(".gif") for n in names)


def test_fetch_europepmc_when_landing_blocks(tmp_path):
    doi = "10.3390/w11112316"
    work = {"title": "PFAS groundwater", "publication_year": 2019,
            "authorships": [{"author": {"display_name": "Wei Liu"}}],
            "open_access": {"oa_status": "gold"},
            "ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6997942/"},
            "primary_location": {"landing_page_url": "https://www.mdpi.com/1660-4601/19/11/2316"},
            "best_oa_location": None, "locations": []}
    inner = _zip({"si.docx": b"word"})
    epmc_zip = _zip({"w-11-02316-s001.zip": inner})
    epmc_xml = b"<article><body><sec><p>PFOS 1.2 ng/L</p></sec></body></article>"
    routes = {
        "https://api.openalex.org/works/": _resp("", 200, "application/json", json.dumps(work)),
        "https://api.unpaywall.org/": _resp("", 200, "application/json", json.dumps({"best_oa_location": None})),
        "https://www.mdpi.com/": _resp("", 403, "text/html", "blocked"),
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6997942/supplementaryFiles":
            _resp("", 200, "application/zip", epmc_zip),
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6997942/fullTextXML":
            _resp("", 200, "application/xml", epmc_xml),
    }
    f = Fetcher(tmp_path, email="lab@example.edu", session=FakeSession(routes), delay=0)
    r = f.fetch({"doi": doi})
    assert r.status == "ready", r.notes
    assert any(n == "europepmc_fulltext.xml" for n in FULLTEXT_XML)
    assert (tmp_path / r.paper_id / "europepmc_fulltext.xml").exists()
    assert len(r.si_paths) >= 1
    assert any("si.docx" in Path(p).name for p in r.si_paths)


def test_html_instead_of_pdf_is_rejected(tmp_path):
    f = Fetcher(tmp_path, session=FakeSession({"https://x.org/a.pdf": _resp("", 200, "text/html", "<html>login</html>")}),
                delay=0)
    p, err = f._download("https://x.org/a.pdf", tmp_path / "a.pdf", expect_pdf=True)
    assert p is None and "HTML page" in err


def test_si_found_by_doi_when_openalex_has_no_pmcid_and_server_hiccups(tmp_path):
    doi, epmc = "10.3390/w1", "https://www.ebi.ac.uk/europepmc/webservices/rest/"
    work = {"title": "t", "publication_year": 2022, "authorships": [{"author": {"display_name": "Wei Liu"}}],
            "primary_location": {"landing_page_url": "https://www.mdpi.com/1"}}
    landing = '<a href="https://pubs.acs.org/doi/suppl/10.1021/other/suppl_file/si_001.pdf">SI of a cited paper</a>'
    answers = iter([_resp("", 500, "text/plain"), _resp("", 200, "application/zip", _zip({"si.xlsx": b"x"}))])
    hits = {"resultList": {"result": [{"doi": "10.3390/other", "pmcid": "PMC9"}, {"doi": doi, "pmcid": "PMC1"}]}}
    s = FakeSession({"https://api.openalex.org/works/": _resp("", 200, "application/json", json.dumps(work)),
                     "https://www.mdpi.com/": lambda u: _resp(u, 200, "text/html", landing),
                     "https://pubs.acs.org/": _resp("", 200, "application/pdf", PDF),
                     epmc + "search": _resp("", 200, "application/json", json.dumps(hits)),
                     epmc + "PMC1/supplementaryFiles": lambda u: next(answers),
                     epmc + "PMC1/fullTextXML": _resp("", 200, "application/xml", b"<article><body>x</body></article>")})
    r = Fetcher(tmp_path, session=s, delay=0).fetch({"doi": doi})
    assert r.status == "ready" and [Path(p).name for p in r.si_paths] == ["europepmc_supp__si.xlsx"]


def test_attach_picks_up_files_saved_by_hand(tmp_path):
    import yaml
    from pfas_scraper.fetch import FetchResult, attach
    rs = [FetchResult(doi=f"10.1/{i}", paper_id=i, status="blocked") for i in ("A", "B")]
    (tmp_path / "A" / "si").mkdir(parents=True)
    write_manifest(rs, tmp_path)
    (tmp_path / "A" / "1-s2.0-main.pdf").write_bytes(PDF)
    (tmp_path / "A" / "si" / "mmc1.zip").write_bytes(_zip({"S2.xlsx": b"x"}))
    changed, missing = attach(tmp_path)
    assert changed == ["A"] and [r.paper_id for r in missing] == ["B"]
    p = yaml.safe_load((tmp_path / "papers_auto.yaml").read_text())["papers"]
    assert [(x["id"], len(x["si"])) for x in p] == [("A", 1)]
    assert attach(tmp_path)[0] == []   # safe to repeat
    write_manifest([FetchResult(doi="10.1/x1", paper_id="W", status="blocked"),
                    FetchResult(doi="10.1/x2", paper_id="W", status="pdf_only")], tmp_path)
    assert {r.doi: r.paper_id for r in attach(tmp_path)[1]} == {"10.1/x1": "W_x1", "10.1/x2": "W"}


def test_unreadable_si_does_not_lose_the_paper(tmp_path):
    from pfas_scraper.ingest import load_paper
    (tmp_path / "m.csv").write_text("PFOA 1.2"); (tmp_path / "s.bin").write_bytes(b"?")
    p = load_paper("P", tmp_path / "m.csv", [tmp_path / "s.bin"])
    assert len(p.chunks) == 1 and p.skipped == ["s.bin (ValueError)"]


def test_rerun_skips_what_is_on_disk_and_retries_blocked(tmp_path):
    from pfas_scraper.fetch import FetchResult, already_fetched
    write_manifest([FetchResult(doi="10.1/a", paper_id="A", status="pdf_only"),
                    FetchResult(doi="10.1/b", paper_id="B", status="blocked")], tmp_path)
    (tmp_path / "A").mkdir()
    (tmp_path / "A" / "main.pdf").write_bytes(PDF)
    r, = already_fetched(tmp_path)
    assert r.doi == "10.1/a" and r.pdf_path.endswith("main.pdf")
    assert norm_doi("https://doi.org/10.1021/acs.est.3c10098?urlappend=%3Fref") == "10.1021/acs.est.3c10098"
