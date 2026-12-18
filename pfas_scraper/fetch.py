"""Discover + fetch: DOIs -> paper PDF + Supplementary Information on disk.

Routes, tried in order for each DOI (all free, all legal):
  1. OpenAlex   (api.openalex.org)      metadata + where open-access copies live
  2. Unpaywall  (api.unpaywall.org)     best legal open-access PDF for a DOI
  3. Landing page of the article        scan for SI / data links (mmc1.docx, ESM, suppl_file, Zenodo...)
  4. Europe PMC (papers with a PMCID)   SI bundle + full-text XML; works when MDPI/ACS/PMC pages 403
  5. Elsevier TDM API (optional key)    full text + SI objects for ScienceDirect papers

Nothing here logs in anywhere or works around a paywall. If a file isn't
openly reachable, the DOI is recorded as blocked with the reason, so the
lab knows which ones need library access or a text-mining key.

Environment variables:
  PFAS_CONTACT_EMAIL   required by Unpaywall; also sent to OpenAlex (polite pool)
  ELSEVIER_API_KEY     optional; from dev.elsevier.com. Open-access articles work from
                       anywhere; subscribed articles only from the campus network/VPN
  ELSEVIER_INSTTOKEN   optional; institutional token from Elsevier (via the library) that
                       grants the subscription off campus
"""
from __future__ import annotations

import csv
import html
import os
import re
import time
import zipfile
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlparse

import requests

OPENALEX = "https://api.openalex.org"
UNPAYWALL = "https://api.unpaywall.org/v2"
ELSEVIER = "https://api.elsevier.com/content"
EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"

FILE_EXT = (".pdf", ".docx", ".doc", ".xlsx", ".xls", ".csv", ".zip", ".txt")
SI_WORDS = re.compile(r"supplement|supporting[\s_-]*info|\bsuppl|\bmmc\d|\besm\b|appendix\s*[a-z]?\b|\bS\d\b|"
                      r"data\s+availability|dataset|\bSI\b", re.I)
SI_URL = re.compile(r"mmc\d+\.\w+|/esm/|suppl_file|/suppl/|downloadSupplement|supplementary|/s\d+(?:$|[?#])|"
                    r"zenodo\.org/record|figshare\.com|pangaea\.de|datadryad\.org|osf\.io|data\.mendeley\.com", re.I)
DATA_REPO = re.compile(r"zenodo\.org|figshare\.com|pangaea\.de|datadryad\.org|osf\.io|data\.mendeley\.com", re.I)
FULLTEXT_XML = ("elsevier_fulltext.xml", "europepmc_fulltext.xml")


def norm_doi(raw: str) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().rstrip(".")
    s = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", s, flags=re.I)
    s = re.sub(r"^doi:\s*", "", s, flags=re.I)
    m = re.search(r"10\.\d{4,9}/\S+", s)
    return re.split(r"[?#]", m.group(0))[0].rstrip(".,;") if m else None


def paper_id(first_author: str | None, year: int | None, doi: str) -> str:
    last = re.sub(r"[^A-Za-z]", "", (first_author or "").split()[-1] if first_author else "") or "Unknown"
    return f"{last}_et_al_{year or 'nd'}"


# ---------------------------------------------------------------- inputs
def load_todo(xlsx: Path, regions: list[str] | None = None, skip_completed: bool = True) -> list[dict]:
    """Rows from the 'Paper list - TO DO' tab with a usable DOI."""
    import openpyxl
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    rows = list(wb["Paper list - TO DO"].iter_rows(values_only=True))
    hi = next(i for i, r in enumerate(rows) if r and "DOI" in [str(c).strip() for c in r if c])
    hdr = [str(c).strip() if c else "" for c in rows[hi]]
    col = {h: i for i, h in enumerate(hdr)}
    want = [r.lower() for r in regions] if regions else None
    out, seen = [], set()
    if skip_completed and "Data overview" in wb.sheetnames:   # already in the lab's database
        over = list(wb["Data overview"].iter_rows(values_only=True))
        if over and "DOI" in over[0]:
            c = over[0].index("DOI")
            seen = {d.lower() for d in (norm_doi(r[c]) for r in over[1:]) if d}
    for r in rows[hi + 1:]:
        if not r:
            continue
        doi = norm_doi(r[col["DOI"]])
        if not doi or doi.lower() in seen:
            continue
        cont = str(r[col["Continent/Ocean"]] or "").strip()
        status = str(r[col["Status"]] or "").strip()
        if want and not any(w in cont.lower() for w in want):
            continue
        if skip_completed and status.lower().startswith("complet"):
            continue
        seen.add(doi.lower())
        out.append(dict(doi=doi, continent=cont, country=str(r[col["Country/Sea"]] or "").strip(),
                        reference=str(r[col["Reference"]] or "").strip(),
                        n_sites=r[col["Number of sampling sites"]], notes=str(r[col["Notes"]] or "").strip()))
    return out


# ---------------------------------------------------------------- link finding
class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href, self._text = None, []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and a.get("href"):
            self._href, self._text = a["href"], [a.get("title") or "", a.get("aria-label") or ""]
        elif tag == "meta" and a.get("name") in ("citation_pdf_url",) and a.get("content"):
            self.links.append((a["content"], "citation_pdf_url"))

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join(t.strip() for t in self._text if t).strip()))
            self._href = None


def find_links(page_html: str, base_url: str) -> dict:
    """-> {'pdf': [...], 'si': [...], 'data_repos': [...]} absolute URLs, de-duplicated, in page order."""
    p = _Links()
    try:
        p.feed(page_html)
    except Exception:
        pass
    pdf, si, repo = [], [], []
    for href, text in p.links:
        href = html.unescape(href.strip())
        if href.startswith(("javascript:", "mailto:", "#")):
            continue
        url = urljoin(base_url, href)
        low = url.lower().split("?")[0]
        if text == "citation_pdf_url":
            pdf.append(url); continue
        if DATA_REPO.search(url):
            repo.append(url); continue
        is_file = low.endswith(FILE_EXT)
        looks_si = bool(SI_URL.search(url)) or bool(SI_WORDS.search(text))
        if looks_si and (is_file or SI_URL.search(url)):
            si.append(url)
        elif is_file and low.endswith(".pdf") and re.search(r"pdf|download|full\s*text", text, re.I):
            pdf.append(url)
    dedup = lambda xs: list(dict.fromkeys(xs))
    return {"pdf": dedup(pdf), "si": dedup(si), "data_repos": dedup(repo)}


def from_other_paper(url: str, doi: str) -> bool:
    """SI links in the reference list belong to the cited papers; their data must not end up under this DOI."""
    u = unquote(unquote(url)).lower()
    return "scholar.google" in u or "scholar_lookup" in u or (
        re.search(r"10\.\d{4,9}/", u) is not None and doi.lower() not in u)


# ---------------------------------------------------------------- record
@dataclass
class FetchResult:
    doi: str
    paper_id: str = ""
    title: str = ""
    year: int | None = None
    continent: str = ""
    country: str = ""
    oa_status: str = ""
    landing_url: str = ""
    pdf_path: str = ""
    si_paths: list[str] = field(default_factory=list)
    data_repo_links: list[str] = field(default_factory=list)
    status: str = "pending"      # ready | pdf_only | si_only | blocked | not_found | error
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- fetcher
class Fetcher:
    def __init__(self, out_dir: Path, email: str | None = None, elsevier_key: str | None = None,
                 session: requests.Session | None = None, delay: float = 1.0, max_mb: int = 60,
                 elsevier_insttoken: str | None = None):
        self.out = Path(out_dir)
        self.email = email or os.environ.get("PFAS_CONTACT_EMAIL")
        self.els_key = elsevier_key or os.environ.get("ELSEVIER_API_KEY")
        self.els_token = elsevier_insttoken or os.environ.get("ELSEVIER_INSTTOKEN")
        self.oa_key = os.environ.get("OPENALEX_API_KEY")
        self.s = session or requests.Session()
        ua = "GlobalPFAS-scraper/0.1 (academic research; UMass Amherst)"
        if self.email:
            ua += f" mailto:{self.email}"
        self.s.headers.update({"User-Agent": ua})
        self.delay, self.max_bytes = delay, max_mb * 1024 * 1024
        self._last: dict[str, float] = {}

    # -- polite HTTP: one request per host per `delay` seconds
    def _get(self, url: str, **kw) -> requests.Response:
        host = urlparse(url).netloc
        wait = self.delay - (time.time() - self._last.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        self._last[host] = time.time()
        return self.s.get(url, timeout=kw.pop("timeout", 30), **kw)

    def _oa_params(self) -> dict:
        p = {"mailto": self.email} if self.email else {}
        if self.oa_key:
            p["api_key"] = self.oa_key
        return p

    def openalex(self, doi: str) -> dict | None:
        params = self._oa_params()
        r = self._get(f"{OPENALEX}/works/https://doi.org/{quote(doi, safe='/')}", params=params)
        return r.json() if r.status_code == 200 else None

    def unpaywall(self, doi: str) -> dict | None:
        if not self.email:
            return None
        r = self._get(f"{UNPAYWALL}/{quote(doi, safe='/')}", params={"email": self.email})
        return r.json() if r.status_code == 200 else None

    def search_openalex(self, query: str, per_page: int = 25, oa_only: bool = True, pages: int = 1) -> list[dict]:
        """Find new candidate papers, e.g. 'PFAS river surface water Vietnam'."""
        out = []
        flt = "is_oa:true,type:article" if oa_only else "type:article"
        for page in range(1, pages + 1):
            params = {"search": query, "filter": flt, "per-page": per_page, "page": page, **self._oa_params()}
            r = self._get(f"{OPENALEX}/works", params=params)
            if r.status_code != 200:
                break
            for w in r.json().get("results", []):
                d = norm_doi(w.get("doi") or "")
                if d:
                    out.append(dict(doi=d, title=w.get("title") or "", year=w.get("publication_year"),
                                    continent="", country="", reference=w.get("title") or ""))
        return out

    def _download(self, url: str, dest: Path, expect_pdf: bool = False) -> tuple[Path | None, str | None]:
        try:
            r = self._get(url, stream=True, allow_redirects=True, timeout=60)
        except requests.RequestException as e:
            return None, f"request failed: {type(e).__name__}"
        if r.status_code in (401, 402, 403):
            return None, f"HTTP {r.status_code} (paywall or bot block)"
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}"
        ctype = r.headers.get("content-type", "").lower()
        if "text/html" in ctype:
            return None, "got an HTML page instead of a file (login wall, cookie wall or captcha)"
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        with dest.open("wb") as f:
            for chunk in r.iter_content(65536):
                size += len(chunk)
                if size > self.max_bytes:
                    f.close(); dest.unlink(missing_ok=True)
                    return None, f"file larger than {self.max_bytes // 2**20} MB"
                f.write(chunk)
        if expect_pdf and not dest.read_bytes()[:5].startswith(b"%PDF"):
            dest.unlink(missing_ok=True)
            return None, "downloaded file is not a PDF"
        if not expect_pdf:
            dest = self._fix_extension(dest, r.headers.get("content-disposition", ""))
        return dest, None

    @staticmethod
    def _fix_extension(path: Path, disposition: str) -> Path:
        """Links like MDPI's /s1 have no extension: use the server's filename, else sniff the bytes."""
        if path.suffix.lower() in FILE_EXT and path.suffix.lower() != ".zip":
            return path
        m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', disposition or "", re.I)
        name = re.sub(r"[^\w.\-]+", "_", m.group(1))[:80] if m else None
        if not (name and name.lower().endswith(FILE_EXT)):
            head = path.read_bytes()[:4096]
            ext = ".bin"
            if head.startswith(b"%PDF"):
                ext = ".pdf"
            elif head.startswith(b"PK"):
                try:
                    with zipfile.ZipFile(path) as z:
                        names = z.namelist()
                    ext = (".docx" if "word/document.xml" in names else
                           ".xlsx" if "xl/workbook.xml" in names else ".zip")
                except zipfile.BadZipFile:
                    ext = ".bin"
            elif head.startswith(b"\xd0\xcf\x11\xe0"):
                ext = ".doc"   # legacy Office; could also be .xls
            name = path.stem + ext
        new = path.with_name(name)
        if new != path:
            path.replace(new)
        return new

    @staticmethod
    def _name_from(url: str, i: int, ctype_hint: str = "") -> str:
        base = Path(urlparse(url).path).name or f"si_{i}"
        base = re.sub(r"[^\w.\-]+", "_", base)[:80]
        if not base.lower().endswith(FILE_EXT):
            base += ".bin"
        return base

    def _unzip(self, path: Path, depth: int = 0) -> list[Path]:
        """Flatten a zip into data files. Publishers nest the real SI in an inner zip
        (MDPI: s001.zip inside the Europe PMC bundle), so recurse one level. Figures
        (.jpg/.gif) are not in FILE_EXT and are dropped."""
        if path.suffix.lower() != ".zip":
            return [path]
        out = []
        try:
            with zipfile.ZipFile(path) as z:
                for m in z.infolist():
                    name = Path(m.filename).name
                    if not name or not name.lower().endswith(FILE_EXT):
                        continue
                    if m.file_size > self.max_bytes:
                        continue
                    target = path.parent / f"{path.stem}__{name}"
                    target.write_bytes(z.read(m))   # flattened: no path traversal
                    if name.lower().endswith(".zip"):
                        if depth < 1:
                            out += self._unzip(target, depth + 1)
                        continue
                    out.append(target)
        except zipfile.BadZipFile:
            return []
        return out

    # -- Europe PMC: open-access SI bundle and JATS full text, keyed by PMCID
    @staticmethod
    def pmcid(work: dict) -> str | None:
        raw = (work.get("ids") or {}).get("pmcid")
        if not raw:
            return None
        num = re.sub(r"(?i)^pmc", "", str(raw).rstrip("/").split("/")[-1])
        return f"PMC{num}" if num.isdigit() else None

    def find_pmcid(self, doi: str) -> str | None:
        """OpenAlex often has no PMCID for papers that are in PMC; Europe PMC finds them by DOI."""
        try:
            r = self._get(f"{EUROPEPMC}/search", params={"query": f'DOI:"{doi}"', "format": "json"})
            hits = r.json()["resultList"]["result"] if r.status_code == 200 else []
        except (requests.RequestException, ValueError, KeyError):
            return None
        return next((h["pmcid"] for h in hits if h.get("pmcid") and h.get("doi", "").lower() == doi.lower()), None)

    def _get_retry(self, url: str, **kw) -> requests.Response:
        """Europe PMC answers 500 now and then."""
        for i in range(3):
            r = self._get(url, **kw)
            if r.status_code < 500:
                break
            time.sleep(self.delay * 2 ** (i + 1))
        return r

    def europepmc(self, pmcid: str, folder: Path, res: FetchResult, need_text: bool, need_si: bool):
        if need_si:
            dest = folder / "si" / "europepmc_supp.zip"
            try:
                r = self._get_retry(f"{EUROPEPMC}/{pmcid}/supplementaryFiles", timeout=180)
            except requests.RequestException as e:
                r = None
                res.notes.append(f"Europe PMC SI: {type(e).__name__}")
            if r is not None and r.status_code == 200 and r.content[:2] == b"PK":
                if len(r.content) > self.max_bytes:
                    res.notes.append(f"Europe PMC SI larger than {self.max_bytes // 2**20} MB")
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(r.content)
                    files = self._unzip(dest)
                    res.si_paths += [str(x) for x in files]
                    res.notes.append(f"Europe PMC: {len(files)} SI file(s)")
            elif r is not None:
                res.notes.append(f"Europe PMC SI: none (HTTP {r.status_code})")
        if need_text:
            try:
                r = self._get_retry(f"{EUROPEPMC}/{pmcid}/fullTextXML", timeout=120)
            except requests.RequestException as e:
                res.notes.append(f"Europe PMC full text: {type(e).__name__}")
                return
            if r.status_code == 200 and "<body" in r.text:
                (folder / "europepmc_fulltext.xml").write_text(r.text, encoding="utf-8")
                res.notes.append("main text from Europe PMC full-text XML")
            else:
                res.notes.append(f"Europe PMC full text: none (HTTP {r.status_code})")

    # -- Elsevier text-and-data-mining API (only with a key)
    def _els_headers(self, **extra) -> dict:
        h = {"X-ELS-APIKey": self.els_key, **extra}
        if self.els_token:
            h["X-ELS-Insttoken"] = self.els_token
        return h

    def elsevier(self, doi: str, folder: Path, res: FetchResult):
        not_entitled = ("not entitled from this network: open-access articles work anywhere, subscribed "
                        "ones need the campus network/VPN or ELSEVIER_INSTTOKEN")
        r = self._get(f"{ELSEVIER}/article/doi/{quote(doi, safe='/')}",
                      params={"view": "FULL"}, headers=self._els_headers(Accept="text/xml"))
        if r.status_code in (401, 403):
            res.notes.append(f"Elsevier API HTTP {r.status_code}: {not_entitled}")
            return
        if r.status_code != 200:
            res.notes.append(f"Elsevier API HTTP {r.status_code}")
            return
        xml = r.text
        if "<ce:para" not in xml and "<ce:sections" not in xml and "<originalText" not in xml:
            res.notes.append(f"Elsevier API returned metadata/abstract only, {not_entitled}")
            return
        (folder / "elsevier_fulltext.xml").write_text(xml, encoding="utf-8")
        # SI files are listed as <object ... ref="mmc1" mimetype="...">URL</object>
        for i, m in enumerate(re.finditer(r'<object[^>]*ref="(mmc\d+)"[^>]*>(https?://[^<]+)</object>', xml)):
            url = html.unescape(m.group(2))
            p, err = self._download_els(url, folder / "si", m.group(1))
            if p:
                res.si_paths += [str(x) for x in self._unzip(p)]
            elif err:
                res.notes.append(f"Elsevier SI {m.group(1)}: {err}")
        if not res.pdf_path:
            res.notes.append("Elsevier full text saved as XML (elsevier_fulltext.xml)")

    def _download_els(self, url: str, folder: Path, ref: str):
        try:
            r = self._get(url, headers=self._els_headers(), timeout=60)
        except requests.RequestException as e:
            return None, type(e).__name__
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}"
        ext = {"application/pdf": ".pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
               "application/msword": ".doc", "application/vnd.ms-excel": ".xls", "application/zip": ".zip",
               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx"}.get(
            r.headers.get("content-type", "").split(";")[0], Path(urlparse(url).path).suffix or ".bin")
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / f"{ref}{ext}"
        p.write_bytes(r.content)
        return p, None

    # -- one DOI, end to end
    def fetch(self, item: dict) -> FetchResult:
        doi = item["doi"]
        res = FetchResult(doi=doi, continent=item.get("continent", ""), country=item.get("country", ""))
        try:
            w = self.openalex(doi)
        except requests.RequestException as e:
            res.status, res.notes = "error", [f"OpenAlex unreachable: {type(e).__name__}"]
            return res
        if not w:
            res.status, res.notes = "not_found", ["DOI not in OpenAlex"]
            return res
        auth = (w.get("authorships") or [{}])[0].get("author", {}).get("display_name")
        res.title, res.year = w.get("title") or "", w.get("publication_year")
        res.paper_id = paper_id(auth, res.year, doi)
        res.oa_status = (w.get("open_access") or {}).get("oa_status", "")
        res.landing_url = (w.get("primary_location") or {}).get("landing_page_url") or f"https://doi.org/{doi}"
        folder = self.out / res.paper_id
        if folder.exists() and any(folder.iterdir()):
            res.paper_id += "_" + re.sub(r"\W", "", doi.split("/")[-1])[-6:]
            folder = self.out / res.paper_id
        folder.mkdir(parents=True, exist_ok=True)

        # 1-2) candidate PDF urls from OpenAlex + Unpaywall
        pdf_urls = []
        for loc in [w.get("best_oa_location") or {}] + (w.get("locations") or []):
            if loc and loc.get("pdf_url"):
                pdf_urls.append(loc["pdf_url"])
        try:
            u = self.unpaywall(doi)
        except requests.RequestException:
            u = None
        if u:
            for loc in [u.get("best_oa_location") or {}] + (u.get("oa_locations") or []):
                if loc and loc.get("url_for_pdf"):
                    pdf_urls.append(loc["url_for_pdf"])
        elif not self.email:
            res.notes.append("Unpaywall skipped: set PFAS_CONTACT_EMAIL")

        # 3) landing page: SI links, data repos, and a PDF link if we still need one
        links = {"pdf": [], "si": [], "data_repos": []}
        try:
            r = self._get(res.landing_url, allow_redirects=True)
            if r.status_code == 200 and "html" in r.headers.get("content-type", ""):
                links = find_links(r.text, r.url)
            else:
                res.notes.append(f"landing page HTTP {r.status_code}")
        except requests.RequestException as e:
            res.notes.append(f"landing page unreachable: {type(e).__name__}")
        pdf_urls += links["pdf"]
        res.data_repo_links = links["data_repos"]

        for url in dict.fromkeys(pdf_urls):
            p, err = self._download(url, folder / "main.pdf", expect_pdf=True)
            if p:
                res.pdf_path = str(p); break
            res.notes.append(f"pdf {urlparse(url).netloc}: {err}")

        for i, url in enumerate([u for u in links["si"] if not from_other_paper(u, doi)][:15]):
            p, err = self._download(url, folder / "si" / self._name_from(url, i))
            if p:
                res.si_paths += [str(x) for x in self._unzip(p)]
            else:
                res.notes.append(f"SI {Path(urlparse(url).path).name or url}: {err}")

        # 4) Europe PMC: same open-access files, served without the publisher's bot wall
        pmc = None
        if not res.pdf_path or not res.si_paths:
            pmc = self.pmcid(w) or self.find_pmcid(doi)
        if pmc:
            self.europepmc(pmc, folder, res, need_text=not res.pdf_path, need_si=not res.si_paths)

        # 5) Elsevier API for ScienceDirect papers we couldn't get openly
        has_text = bool(res.pdf_path) or any((folder / n).exists() for n in FULLTEXT_XML)
        if doi.startswith("10.1016/") and self.els_key and (not has_text or not res.si_paths):
            self.elsevier(doi, folder, res)
        elif doi.startswith("10.1016/") and not self.els_key and (not has_text or not res.si_paths):
            res.notes.append("Elsevier paper: set ELSEVIER_API_KEY to fetch full text + SI via the TDM API")

        has_text = bool(res.pdf_path) or any((folder / n).exists() for n in FULLTEXT_XML)
        res.status = ("ready" if has_text and res.si_paths else "pdf_only" if has_text
                      else "si_only" if res.si_paths else "blocked")
        return res


# ---------------------------------------------------------------- outputs
def read_manifest(out_dir: Path) -> list[FetchResult]:
    with (out_dir / "fetch_manifest.csv").open(encoding="utf-8", newline="") as f:
        return [FetchResult(doi=r["doi"], paper_id=r["paper_id"], title=r["title"], year=r["year"],
                            continent=r["continent"], country=r["country"], oa_status=r["oa_status"], status=r["status"],
                            data_repo_links=r["data_repos"].split(), notes=r["notes"].split(" | ") if r["notes"] else [])
                for r in csv.DictReader(f)]


def _refresh(r: FetchResult, out_dir: Path):
    """Set paths and status from the files on disk."""
    folder = out_dir / r.paper_id
    pdfs = sorted(folder.glob("*.pdf"), key=lambda p: p.name != "main.pdf")
    r.pdf_path = str(pdfs[0]) if pdfs else ""
    si = folder / "si"
    r.si_paths = [str(p) for p in sorted(si.iterdir()) if p.suffix.lower() in FILE_EXT
                  and p.suffix.lower() != ".zip"] if si.exists() else []
    has_text = bool(pdfs) or any((folder / n).exists() for n in FULLTEXT_XML)
    r.status = ("ready" if has_text and r.si_paths else "pdf_only" if has_text
                else "si_only" if r.si_paths else "blocked")


def already_fetched(out_dir: Path) -> list[FetchResult]:
    """Papers an earlier run into this folder got; blocked ones are left out so they are tried again."""
    if not (Path(out_dir) / "fetch_manifest.csv").exists():
        return []
    old = [r for r in read_manifest(Path(out_dir)) if r.paper_id]
    for r in old:
        _refresh(r, Path(out_dir))
    return [r for r in old if r.status in ("ready", "pdf_only")]


def attach(out_dir: Path) -> tuple[list[str], list[FetchResult]]:
    """Pick up files added by hand: <paper_id>/main.pdf and <paper_id>/si/*.
    Returns (papers whose status changed, papers still missing something) and rewrites the manifest and papers_auto.yaml."""
    out_dir, unzipper = Path(out_dir), Fetcher(out_dir)
    results, changed = read_manifest(out_dir), []
    owner: dict[str, FetchResult] = {}   # two blocked papers can share an id; whoever has the files keeps it
    for r in sorted(results, key=lambda r: r.status == "blocked"):
        if owner.setdefault(r.paper_id, r) is not r and r.paper_id:
            r.paper_id += "_" + re.sub(r"\W", "", r.doi.split("/")[-1])[-6:]
    for r in results:
        if not r.paper_id:
            continue
        folder = out_dir / r.paper_id
        (folder / "si").mkdir(parents=True, exist_ok=True)
        for z in (folder / "si").glob("*.zip"):
            if not any((folder / "si").glob(f"{z.stem}__*")):
                unzipper._unzip(z)
        before = r.status
        _refresh(r, out_dir)
        if r.status != before:
            changed.append(r.paper_id)
    write_manifest(results, out_dir)
    return changed, [r for r in results if r.status != "ready"]


def write_manifest(results: list[FetchResult], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "fetch_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["paper_id", "doi", "status", "year", "continent", "country", "oa_status", "pdf", "n_si",
                    "data_repos", "title", "notes"])
        for r in results:
            w.writerow([r.paper_id, r.doi, r.status, r.year, r.continent, r.country, r.oa_status,
                        "yes" if r.pdf_path else "", len(r.si_paths), " ".join(r.data_repo_links),
                        r.title, " | ".join(r.notes)])
    # papers.yaml the extraction pipeline can run directly
    import yaml
    papers = []
    for r in results:
        main = r.pdf_path or next((str(Path(out_dir) / r.paper_id / n) for n in FULLTEXT_XML
                                   if (Path(out_dir) / r.paper_id / n).exists()), "")
        if not main:
            continue
        rel = lambda p: os.path.relpath(p, out_dir)
        papers.append({"id": r.paper_id, "article": r.paper_id, "region": f"{r.continent} - {r.country}".strip(" -"),
                       "doi": r.doi, "main": rel(main), "si": [rel(s) for s in r.si_paths]})
    db = os.path.relpath(Path(__file__).resolve().parent.parent / "data_src" / "Data + Data Sources"
                         / "Global PFAS Database.xlsx", out_dir)
    (out_dir / "papers_auto.yaml").write_text(
        "# generated by `pfas_scraper fetch`; run with: python -m pfas_scraper run "
        f"{out_dir / 'papers_auto.yaml'}\n" +
        yaml.safe_dump({"root": ".", "database": db, "papers": papers}, sort_keys=False, allow_unicode=True),
        encoding="utf-8")
