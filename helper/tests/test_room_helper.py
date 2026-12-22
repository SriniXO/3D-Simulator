"""Checks the helper with a stand-in for Kaggle: python helper/tests/test_room_helper.py (needs no packages, no account)."""
import http.client
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import room_helper as rh

JPG = b"\xff\xd8\xff\xe0" + b"0" * 2000


def room_zip(segmentation="sam3"):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("room_scene.json", json.dumps({"room": {}, "objects": [], "twin": {"source": {"segmentation": segmentation}}}))
    return b.getvalue()


class FakeKaggle:
    """Answers like Kaggle: the photo needs a moment, then the run is queued, running and complete."""
    user = "tester"

    def __init__(self, end="complete", result=None, log="", states=("queued", "running")):
        self.end, self.result, self.log_text = end, result or room_zip(), log
        self.states, self.uploads, self.notebooks, self.ready, self.asked = list(states), [], [], 0, []

    def upload_photo(self, name, data): self.uploads.append((name, data))

    def photo_ready(self, name):
        self.ready += 1
        return self.ready > 1

    def start(self, notebook):
        self.notebooks.append(json.loads(notebook))
        return 7

    def status(self, version):
        self.asked.append(version)
        s = self.states.pop(0) if self.states else self.end
        if isinstance(s, Exception):
            raise s
        return s, ""

    def log(self, version): return self.log_text

    def download(self, version, folder):
        p = Path(folder) / "room_twin_20270101_1200.zip"
        p.write_bytes(self.result)
        return p


def finish(jobs, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        if jobs.job["stage"] not in rh.ACTIVE:
            return jobs.job
        time.sleep(0.01)
    raise AssertionError(f"still {jobs.job}")


class HelperTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rooms = Path(self.tmp.name)

    def jobs(self, kaggle): return rh.Jobs(kaggle, rooms=self.rooms, poll_s=0.01)

    def test_photo_becomes_room(self):
        k = FakeKaggle()
        jobs = self.jobs(k)
        jobs.add(JPG)
        with self.assertRaises(rh.UserError):
            jobs.add(JPG)   # one at a time
        job = finish(jobs)
        self.assertEqual((job["stage"], job["segmentation"]), ("done", "sam3"))
        self.assertEqual(jobs.list_rooms(), [job["id"]])
        self.assertEqual(set(k.asked), {7})
        settings = next(c["source"] for c in k.notebooks[0]["cells"] if "SOURCE = " in c["source"])
        self.assertIn('SOURCE = "kaggle_input"', settings)
        self.assertIn(f'INPUT_IMAGE = "{k.uploads[0][0]}"', settings)
        compile(settings, "settings", "exec")

    def test_failed_run_says_why(self):
        log = json.dumps([{"stream_name": "stderr", "time": 1, "data": "Traceback\n\x1b[0;31mRuntimeError\x1b[0m: Command failed\n"}])
        jobs = self.jobs(FakeKaggle(end="error", log=log))
        jobs.add(JPG)
        self.assertEqual(finish(jobs)["error"], "RuntimeError: Command failed")

    def test_damaged_room(self):
        jobs = self.jobs(FakeKaggle(result=b"nope"))
        jobs.add(JPG)
        self.assertIn("damaged", finish(jobs)["error"])
        self.assertEqual(jobs.list_rooms(), [])

    def test_lost_connection_keeps_waiting(self):
        jobs = self.jobs(FakeKaggle(states=[ConnectionError("x"), "running"]))
        jobs.add(JPG)
        self.assertEqual(finish(jobs)["stage"], "done")

    def test_restart_picks_the_run_up_again(self):
        base = {"id": "20270101_120000", "started": time.time(), "error": "", "note": "", "url": ""}
        (self.rooms / "job.json").write_text(json.dumps({**base, "stage": "running", "version": 3}))
        k = FakeKaggle()
        self.assertEqual(finish(self.jobs(k))["stage"], "done")
        self.assertEqual((set(k.asked), k.uploads), ({3}, []))
        (self.rooms / "job.json").write_text(json.dumps({**base, "stage": "uploading"}))
        self.assertEqual(self.jobs(k).job["stage"], "error")

    def test_wrong_files(self):
        for data in (b"hello world, not a photo", b"\0\0\0\x18ftypheic" + b"0" * 50):
            with self.assertRaises(rh.UserError):
                rh.photo_type(data)

    def test_server_only_talks_to_its_own_page(self):
        class H(rh.Handler):
            jobs = self.jobs(FakeKaggle())
        srv = rh.Server(("127.0.0.1", 0), H)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port = srv.server_port

        def ask(method, path, body=None, **headers):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
            r = c.getresponse()
            return r.status, r.read()

        me = f"http://127.0.0.1:{port}"
        self.assertEqual(ask("GET", "/")[0], 200)
        self.assertEqual(ask("GET", "/api/status", Host="evil.example")[0], 403)
        self.assertEqual(ask("GET", "/api/status", Origin="https://evil.example")[0], 403)
        self.assertEqual(ask("GET", "/../helper/room_helper.py")[0], 404)
        self.assertEqual(ask("GET", "/api/rooms/..%2Fjob.zip")[0], 404)
        self.assertEqual(ask("POST", "/api/photo", JPG, Origin=me)[0], 404)
        self.assertEqual(ask("POST", "/api/photo", b"text", Origin=me, X_Room_Helper="1")[0], 400)
        self.assertEqual(ask("POST", "/api/photo", JPG, Origin=me, X_Room_Helper="1")[0], 200)
        job = finish(H.jobs)
        self.assertEqual(ask("GET", f"/api/rooms/{job['id']}.zip"), (200, room_zip()))


if __name__ == "__main__":
    unittest.main()
