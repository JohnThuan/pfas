"""Message Batches without the network: a fake client records the request and returns canned results."""
import json
from types import SimpleNamespace as NS

from pfas_scraper.batch import collect, pending_paper_ids, submit
from pfas_scraper.ingest import Chunk


class FakeBatches:
    def __init__(self):
        self.sent = None

    def create(self, requests):
        self.sent = requests
        return NS(id="msgbatch_1")

    def retrieve(self, bid):
        return NS(processing_status="ended", request_counts=NS(succeeded=1, errored=1, canceled=0, expired=0))

    def results(self, bid):
        cid_ok, cid_bad = self.sent[0]["custom_id"], self.sent[1]["custom_id"]
        tool = NS(type="tool_use", input={"paper": {"first_author": "A", "year": 2020}, "sites": [],
                                          "measurements": [], "flags": []})
        msg = NS(content=[tool], model="m", usage=NS(input_tokens=10, output_tokens=5), stop_reason="tool_use")
        return [NS(custom_id=cid_ok, result=NS(type="succeeded", message=msg)),
                NS(custom_id=cid_bad, result=NS(type="errored"))]


def test_batch_submit_and_collect(tmp_path):
    fake = NS(messages=NS(batches=FakeBatches()))
    chunk = Chunk(source="main", page=1, text="PFOA 1.2 ng/L at site S1")
    bid = submit([("Wang et al 2015", [chunk]), ("Gao_2020", [chunk])], tmp_path, "m", 1000, client=fake)
    assert bid == "msgbatch_1"
    sent = fake.messages.batches.sent
    assert [r["custom_id"] for r in sent] == ["Wang_et_al_2015", "Gao_2020"]
    assert sent[0]["params"]["tools"][0]["name"] == "record_pfas_data"
    assert pending_paper_ids(tmp_path) == {"Wang et al 2015", "Gao_2020"}
    lines = collect(tmp_path, client=fake)
    assert "saved 1 extractions" in lines[0] and "Gao_2020 (errored)" in lines[0]
    saved = json.loads((tmp_path / "Wang et al 2015.json").read_text())
    assert saved["_meta"]["backend"] == "batch" and saved["_meta"]["output_tokens"] == 5
    assert pending_paper_ids(tmp_path) == set()
