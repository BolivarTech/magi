# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-11
"""The loopback stand-ins the tests build end their threads when cleaned up."""

import socket
import unittest

from smoke.tests import support


class GarbageEndpointCleanupTests(unittest.TestCase):
    """A thread blocked in accept() must end when the endpoint is cleaned up."""

    def test_cleanup_ends_a_thread_blocked_in_accept(self) -> None:
        probe = unittest.TestCase()
        url, thread = support.garbage_endpoint(probe, b"HTTP/1.1 200 OK\r\n\r\nnot json")
        self.assertTrue(url.startswith("http://127.0.0.1:"))
        self.assertTrue(thread.is_alive())
        probe.doCleanups()
        self.assertFalse(thread.is_alive(), "the accept thread outlived the cleanup")

    def test_the_endpoint_answers_its_payload(self) -> None:
        url, _ = support.garbage_endpoint(self, b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabc")
        host, port = url.rsplit("/", 1)[-1].split(":")
        with socket.create_connection((host, int(port)), timeout=support.THREAD_JOIN_TIMEOUT_S) as conn:
            conn.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            self.assertIn(b"abc", conn.recv(1024))
