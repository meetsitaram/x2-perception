"""Serve the TensorBoard links page with caching off (2026-12-02: python -m http.server sent no Cache-Control, so browsers kept
showing yesterday's page after it was regenerated).   python serve_links.py PORT DIR"""
import functools, http.server, sys


class NoCache(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Expires", "0")
        super().end_headers()


port, root = int(sys.argv[1]), sys.argv[2]
http.server.ThreadingHTTPServer(("0.0.0.0", port), functools.partial(NoCache, directory=root)).serve_forever()
