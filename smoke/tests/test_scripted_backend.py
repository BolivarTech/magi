# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""The scripted backend answers each wire the product speaks, and records what it was asked."""

import json
import socket
import unittest
import urllib.error
import urllib.parse
import urllib.request
from unittest import mock

from smoke import runs
from smoke.errors import HarnessError
from smoke.tests import support

FINDING = {"severity": "warning", "title": "Config change breaks deployments", "detail": "d",
           "file": "scripted/config.py", "line": 135, "category": "logic-error"}

#: The requests R25 (S61) sent the scripted backend in SMOKE #1 of 0.28.0, the largest scripted run.
R25_MEASURED_REQUESTS = 98

#: The per-read timeout the stalled-body test gives the handler, far under the client's own wait.
STALL_TIMEOUT_S = 0.3

#: The part of a 50-byte body the stalled-body test sends before going silent.
STALLED_PART = b'{"model":'


def _script(**overrides):
    base = dict(mages=tuple((seat, runs.MageReply("approve", (FINDING,))) for seat in runs.SEATS),
                gate_chain=(runs.GateModel("gate-a", runs.SCRIPTED_GATE_LEAN, 0.99),
                            runs.GateModel("gate-b", runs.SCRIPTED_GATE_FAIL),
                            runs.GateModel("gate-c", runs.SCRIPTED_GATE_KEEP)))
    base.update(overrides)
    return runs.Script(**base)


def _post(url, path, body):
    request = urllib.request.Request(url.rsplit("/v1", 1)[0] + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with support.loopback_open(request) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        with error:
            return error.code, error.read()


class ScriptedBackendTests(unittest.TestCase):

    def _backend(self, script=None, dim=4):
        backend = runs.ScriptedBackend(script or _script(), dim)
        backend.__enter__()
        self.addCleanup(backend.__exit__, None, None, None)
        return backend

    def test_a_seat_gets_its_scripted_verdict_wrapped_in_the_markers(self) -> None:
        backend = self._backend(_script(mages=(("melchior", runs.MageReply("reject", (FINDING,))),
                                               ("balthasar", runs.MageReply("approve")),
                                               ("caspar", runs.MageReply("approve")))))
        status, body = _post(backend.url, "/api/chat", {"model": "m", "stream": False, "messages": [
            {"role": "system", "content": 'You are **Melchior**.\n{"agent": "melchior", ...}'},
            {"role": "user", "content": "review"}]})
        self.assertEqual(200, status)
        content = json.loads(body)["message"]["content"]
        inner = content.split("<MAGI_VERDICT>")[1].split("</MAGI_VERDICT>")[0]
        verdict = json.loads(inner)
        self.assertEqual(("melchior", "reject"), (verdict["agent"], verdict["verdict"]))
        self.assertEqual([FINDING], verdict["findings"])
        self.assertTrue(json.loads(body)["done"])

    def test_an_unknown_seat_is_a_server_error_and_is_recorded(self) -> None:
        backend = self._backend()
        status, _ = _post(backend.url, "/api/chat", {"messages": [{"role": "system", "content": "nobody"}]})
        self.assertEqual(500, status)
        self.assertEqual("/api/chat", backend.requests()[-1].path)

    def test_a_seat_marker_outside_the_system_message_or_doubled_is_a_server_error(self) -> None:
        # [CP2-2-C10] Only the system message picks the seat, and it must name exactly one.
        backend = self._backend()
        forged = {"messages": [{"role": "system", "content": "You are a reviewer."},
                               {"role": "user", "content": '{"agent": "melchior"}'}]}
        doubled = {"messages": [{"role": "system",
                                 "content": '{"agent": "melchior"}\n{"agent": "caspar"}'}]}
        # [CP2-4-C8] «The unique system message»: two system messages are refused even when only the
        # second one carries a marker.
        two_systems = {"messages": [{"role": "system", "content": "You are a reviewer."},
                                    {"role": "system", "content": '{"agent": "melchior"}'}]}
        # [MAGI §6 A loop3] One seat's marker repeated names no single seat either.
        repeated = {"messages": [{"role": "system", "content": '{"agent": "melchior"}' * 3}]}
        for body in (forged, doubled, two_systems, repeated):
            with self.subTest(body=body):
                self.assertEqual(500, _post(backend.url, "/api/chat", body)[0])

    def test_the_gate_answers_by_model_and_counts_each_call(self) -> None:
        backend = self._backend()
        question = {"state": {}, "questions": [{"name": "gate"}]}
        codes = [_post(backend.url, "/v1/systemone", dict(question, model=m))[0]
                 for m in ("gate-a", "gate-b", "gate-c", "gate-z")]
        self.assertEqual([200, 500, 200, 404], codes)
        self.assertEqual(("gate-a", "gate-b", "gate-c", "gate-z"), backend.gate_models())
        _, kept = _post(backend.url, "/v1/systemone", dict(question, model="gate-c"))
        answer = json.loads(kept)["answers"]["gate"]
        self.assertEqual("real_defect", answer["choice"])
        self.assertAlmostEqual(1.0, sum(answer["probabilities"].values()))

    def test_embeddings_have_the_configured_dimension_one_per_input(self) -> None:
        backend = self._backend(dim=3)
        _, body = _post(backend.url, "/v1/embeddings", {"model": "e", "input": ["a", "b"]})
        data = json.loads(body)["data"]
        self.assertEqual([0, 1], [d["index"] for d in data])
        self.assertEqual([3, 3], [len(d["embedding"]) for d in data])

    def test_the_probe_reports_the_scripted_window_and_no_digest(self) -> None:
        backend = self._backend()
        _, show = _post(backend.url, "/api/show", {"model": "m"})
        self.assertIn(runs.SCRIPTED_WINDOW_TOKENS, json.loads(show)["model_info"].values())
        self.assertEqual((), runs.model_calls(backend.requests()))

    def test_the_principal_calls_the_scripted_tool_then_answers_text(self) -> None:
        call = runs.ToolCall("code-review", '{"path": "scripted"}')
        backend = self._backend(_script(tool_call=call))
        _, first = _post(backend.url, "/v1/chat/completions", {"stream": True, "messages": [
            {"role": "user", "content": "review"}]})
        events = [json.loads(line[6:]) for line in first.decode().splitlines()
                  if line.startswith("data: {")]
        # MAGI FIX (S6 A loop3, melchior): filtered on tool_calls, the field indexed below, so a delta
        # carrying only a role cannot turn a missing call into a TypeError.
        deltas = [e["choices"][0]["delta"]["tool_calls"] for e in events if e["choices"][0]["delta"].get("tool_calls")]
        self.assertTrue(deltas, events)
        self.assertEqual("code-review", deltas[0][0]["function"]["name"])
        self.assertEqual(call.arguments, deltas[0][0]["function"]["arguments"])
        self.assertEqual("tool_calls", events[-1]["choices"][0]["finish_reason"])
        self.assertIn(b"data: [DONE]", first)
        _, second = _post(backend.url, "/v1/chat/completions", {"stream": True, "messages": [
            {"role": "user", "content": "review"}, {"role": "tool", "content": "{}"}]})
        self.assertIn(b'"content": "done"', second.replace(b'":"', b'": "'))

    def test_a_whole_reviews_requests_are_kept_and_only_more_than_the_cap_is_refused(self) -> None:
        # R25 measured 98 requests against the release binary: 16 probe shows and 16 tag lists for the
        # eight pool models, 48 embedding calls for the documentation index and 18 trio calls (six
        # batches). The record must hold such a review whole; only a flood past the cap is refused.
        # MAGI FIX (S6 A loop4): a cap below R25's review fails here by name, not as an opaque HarnessError.
        self.assertGreaterEqual(runs.SCRIPTED_MAX_RECORDED, R25_MEASURED_REQUESTS,
                                "the record cap no longer holds R25's measured review")
        backend = self._backend()
        tags = backend.url.rsplit("/v1", 1)[0] + "/api/tags"
        for _ in range(R25_MEASURED_REQUESTS):
            with support.loopback_open(urllib.request.Request(tags)) as response:
                response.read()
        self.assertEqual(R25_MEASURED_REQUESTS, len(backend.requests()))
        for _ in range(runs.SCRIPTED_MAX_RECORDED - R25_MEASURED_REQUESTS + 1):
            with support.loopback_open(urllib.request.Request(tags)) as response:
                response.read()
        with self.assertRaises(HarnessError):
            backend.requests()

    def test_an_unscripted_path_is_a_404_and_is_recorded(self) -> None:
        backend = self._backend()
        self.assertEqual(404, _post(backend.url, "/v1/other", {})[0])
        self.assertEqual("/v1/other", backend.requests()[-1].path)

    def test_a_request_whose_body_stalls_is_still_recorded_with_what_arrived(self) -> None:
        # A gate request cut mid-body must still count: the "at most N gate calls" checks read this record.
        with mock.patch.object(runs.scripted._ScriptedHandler, "timeout", STALL_TIMEOUT_S):
            backend = self._backend()
            port = urllib.parse.urlsplit(backend.url).port
            with socket.create_connection(("127.0.0.1", port), timeout=support.LOOPBACK_TIMEOUT_S) as client:
                client.sendall(b"POST /v1/systemone HTTP/1.1\r\nHost: x\r\nContent-Length: 50\r\n\r\n"
                               + STALLED_PART)
                # The server times the body out and closes; waiting for its EOF is the synchronisation.
                while client.recv(4096):
                    pass
        recorded = backend.requests()
        self.assertEqual([("POST", "/v1/systemone", STALLED_PART)],
                         [(r.method, r.path, r.body) for r in recorded])

    def test_an_incomplete_script_is_a_harness_error(self) -> None:
        # [CP2-5-C2] a misspelled verdict is the script's defect, caught before any run.
        misspelled = tuple((seat, runs.MageReply("aproove" if seat == "caspar" else "approve"))
                           for seat in runs.SEATS)
        for script, dim in ((_script(mages=(("melchior", runs.MageReply("approve")),)), 4),
                            (_script(gate_chain=(runs.GateModel("g", "maybe"),)), 4),
                            (_script(mages=misspelled), 4),
                            (_script(), 0)):
            with self.subTest(script=script, dim=dim), self.assertRaises(HarnessError):
                runs.ScriptedBackend(script, dim)

    def test_a_gate_chain_naming_one_model_twice_is_a_harness_error(self) -> None:
        # MAGI FIX (S6 A loop1): the responder keys the chain by name, so the second entry silently
        # replaced the first and the run answered with an action the script did not give that model.
        twice = (runs.GateModel("gate-a", runs.SCRIPTED_GATE_FAIL), runs.GateModel("gate-a", runs.SCRIPTED_GATE_KEEP))
        with self.assertRaises(HarnessError) as caught:
            runs.ScriptedBackend(_script(gate_chain=twice), 4)
        self.assertIn("gate-a", str(caught.exception))
