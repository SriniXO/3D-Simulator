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
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import room_helper as rh

JPG = b"\xff\xd8\xff\xe0" + b"0" * 2000


def room_zip(segmentation="sam3"):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(zipfile.ZipInfo("room_scene.json"), json.dumps({"room": {}, "objects": [], "twin": {"source": {"segmentation": segmentation}}}))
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
        with jobs.lock:                 # held until job.json is written too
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
        self.assertEqual(ask("GET", "/")[0], 302)      # on to the page in frontend/
        self.assertEqual(ask("GET", "/api/status", Host="evil.example")[0], 403)
        self.assertEqual(ask("GET", "/api/status", Origin="https://evil.example")[0], 403)
        self.assertEqual(ask("GET", "/../helper/room_helper.py")[0], 404)
        self.assertEqual(ask("GET", "/api/rooms/..%2Fjob.zip")[0], 404)
        self.assertEqual(ask("POST", "/api/photo", JPG, Origin=me)[0], 404)
        big = ask("POST", "/api/photo", b"0" * (rh.MAX_PHOTO + 1), Origin=me, X_Room_Helper="1")
        self.assertEqual((big[0], b"40 MB" in big[1]), (400, True))          # the reason must reach the page
        self.assertEqual(ask("POST", "/api/photo", b"text", Origin=me, X_Room_Helper="1")[0], 400)
        self.assertEqual(ask("POST", "/api/photo", JPG, Origin=me, X_Room_Helper="1")[0], 200)
        job = finish(H.jobs)
        self.assertEqual(ask("GET", f"/api/rooms/{job['id']}.zip"), (200, room_zip()))


class FakeGpu:
    """Answers like local-gpu/: a room folder, then the lines and files of the SAM 3D script."""
    sam3 = True

    def __init__(self, runs, shapes=True, fail="", labels=("chair", "coffee_table")):
        self.runs, self.shapes, self.fail, self.labels, self.seen = runs, shapes, fail, labels, []

    def shapes_ready(self): return self.shapes

    def make_room(self, photo, desk, on_line):
        self.seen.append((photo.read_bytes(), desk))
        if self.fail == "room":
            raise rh.UserError("no room")
        room = self.runs / "photo_1"
        room.mkdir()
        objects = [{"label": x} for x in self.labels]
        (room / "room_scene.json").write_text(json.dumps({"objects": objects, "furniture": [], "twin": {"source": {"segmentation": "sam3"}}}))
        (room / "image.png").write_bytes(b"png")
        return room

    def make_shapes(self, room, on_line):
        on_line("to do: " + str([(i + 1, x) for i, x in enumerate(self.labels)]))
        if self.fail == "shapes":
            raise rh.UserError("out of memory")
        for i, x in enumerate(self.labels):
            status = "oom" if self.fail == x else "ok"
            on_line(x + " " + json.dumps({"id": i + 1, "status": status}))
        out = self.runs / "photo_1_shapes" / "result"
        (out / "meshes").mkdir(parents=True)
        (out / "scene_meshes.json").write_text("{}")
        (out / "meshes" / "actor_01_chair.glb").write_bytes(b"glb")
        return out

    def tidy(self, room): self.seen.append("tidy")


class GpuTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rooms, self.runs = Path(self.tmp.name) / "rooms", Path(self.tmp.name)

    def run_photo(self, desk=False, **kw):
        gpu = FakeGpu(self.runs, **kw)
        jobs = rh.GpuJobs(gpu, rooms=self.rooms)
        notes, tell = [], jobs._set
        jobs._set = lambda **c: (notes.append(c.get("note")), tell(**c))
        jobs.add(JPG, desk=desk)
        return gpu, jobs, finish(jobs), notes

    def files(self, job):
        with zipfile.ZipFile(self.rooms / f"{job['id']}.zip") as z:
            return set(z.namelist())

    def test_photo_becomes_room_with_shapes(self):
        gpu, jobs, job, notes = self.run_photo(desk=True)
        self.assertEqual((job["stage"], job["mode"], job["segmentation"], job["note"]), ("done", "gpu", "sam3", ""))
        self.assertEqual(self.files(job), {"room_scene.json", "image.png", "scene_meshes.json", "meshes/actor_01_chair.glb"})
        end = time.time() + 5
        while "tidy" not in gpu.seen and time.time() < end:      # it tidies up just after saying "done"
            time.sleep(0.01)
        self.assertEqual(gpu.seen, [(JPG, True), "tidy"])
        self.assertIn("Object 2 of 2: coffee table", notes)
        self.assertEqual(jobs.list_rooms(), [job["id"]])

    def test_failed_shapes_still_give_a_room(self):
        gpu, _, job, _ = self.run_photo(fail="shapes")
        self.assertEqual(job["stage"], "done")
        self.assertIn("out of memory", job["note"])
        self.assertEqual(self.files(job), {"room_scene.json", "image.png"})
        self.assertNotIn("tidy", gpu.seen)

    def test_one_failed_shape_is_named(self):
        gpu, _, job, _ = self.run_photo(fail="coffee_table")
        self.assertIn("coffee table", job["note"])
        self.assertNotIn("tidy", gpu.seen)   # the log says why

    def test_without_sam3d_or_without_objects(self):
        self.assertIn("simple shapes", self.run_photo(shapes=False)[2]["note"])

    def test_empty_room(self):
        self.assertEqual(self.run_photo(labels=())[2]["stage"], "done")

    def test_small_cut_off_box_is_left_out(self):
        def thing(label, size, cut=True, support="floor"):
            return {"label": label, "size": [size, 0.05, 0.05], "cut_by_photo_edge": cut, "support": support}
        objects = [thing("corner", 0.07), thing("shaped", 0.07), thing("inside", 0.07, cut=False), thing("chair", 0.8),
                   thing("under", 0.2), thing("on top", 0.1, cut=False, support="under"), thing("bag", 0.2, support="unseen support 1")]
        room, shapes = self.runs / "r", self.runs / "s"
        (shapes / "meshes").mkdir(parents=True)
        room.mkdir()
        (room / "room_scene.json").write_text(json.dumps({"objects": objects, "furniture": [{"label": "unseen support 1"}], "twin": {}}))
        actors = [{"room_label": o["label"], "mesh": {"source": "sam3d_objects" if o["label"] == "shaped" else "box_proxy",
                                                     "file": f"meshes/{o['label']}.glb"}} for o in objects]
        for o in objects:
            (shapes / "meshes" / f"{o['label']}.glb").write_bytes(b"glb")
        (shapes / "scene_meshes.json").write_text(json.dumps({"actors": actors}))
        with zipfile.ZipFile(io.BytesIO(rh.pack(room, shapes))) as z:
            scene, names = json.loads(z.read("room_scene.json")), z.namelist()
        self.assertEqual([o["label"] for o in scene["objects"]], ["shaped", "inside", "chair", "under", "on top"])
        self.assertEqual(scene["furniture"], [])          # the made-up block under the bag goes too
        self.assertNotIn("meshes/corner.glb", names)
        self.assertIn("meshes/shaped.glb", names)
        self.assertIn("corner", scene["twin"]["notes"][0])

    def test_failed_room_and_closed_window(self):
        _, jobs, job, _ = self.run_photo(fail="room")
        self.assertEqual((job["stage"], job["error"]), ("error", "no room"))
        jobs.file.write_text(json.dumps({**job, "stage": "shaping"}))
        self.assertIn("closed", rh.GpuJobs(FakeGpu(self.runs), rooms=self.rooms).job["error"])

    def test_desk_needs_sam3(self):
        gpu = FakeGpu(self.runs)
        gpu.sam3 = False
        jobs = rh.GpuJobs(gpu, rooms=self.rooms)
        with self.assertRaises(rh.UserError):
            jobs.add(JPG, desk=True)
        self.assertIsNone(jobs.job)


class PageTest(unittest.TestCase):
    def opened(self, answers, process):
        answers = iter(answers)
        with mock.patch.object(rh, "already_running", lambda url: next(answers)), \
             mock.patch.object(rh, "start_frontend", return_value=process) as start, \
             mock.patch.object(rh.webbrowser, "open") as browser, mock.patch("builtins.print"):
            try:
                page = rh.open_page(wait_s=5)
            except rh.UserError:
                page = "error"
        return browser.called, page, start.called

    def test_starts_the_page(self):
        p = mock.Mock(poll=lambda: None)
        self.assertEqual(self.opened([False, False, True], p), (True, p, True))
        p.terminate.assert_not_called()

    def test_uses_a_page_that_already_runs(self):
        self.assertEqual(self.opened([True], None), (True, None, False))

    def test_page_that_crashes(self):
        self.assertEqual(self.opened([False, False], mock.Mock(poll=lambda: 1)), (False, "error", True))

    def test_no_node(self):
        with mock.patch.object(rh.shutil, "which", return_value=None), self.assertRaisesRegex(rh.UserError, "nodejs.org"):
            rh.start_frontend()


if __name__ == "__main__":
    unittest.main()
