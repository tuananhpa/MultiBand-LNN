"""The part of the GitHub releases API that mbda/store.py uses, on this machine: `python tests/fake_github.py PORT`."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

TOKEN = "t0k3n"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, body=b"", **headers):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        for k, v in {"Content-Length": str(len(body)), **headers}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def handle_any(self):
        s, url, method = self.server.state, urlparse(self.path), self.command
        data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        parts = url.path.strip("/").split("/")
        s["calls"].append(f"{method} {url.path}")
        if parts[0] == "storage":                              # like the real storage: refuses a foreign token
            if self.headers.get("Authorization"):
                return self.reply(400, b"token sent to the storage host")
            return self.reply(200, s["files"][int(parts[1])])
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self.reply(401, {"message": "Bad credentials"})
        rest, port = parts[3:], self.server.server_port        # repos/<owner>/<name>/...
        with s["lock"]:
            if s["fail"]:
                s["fail"] -= 1
                return self.reply(502, {"message": "try again"})
            if rest[:2] == ["releases", "tags"]:
                return self.reply(200, s["release"]) if s["release"] else self.reply(404, {})
            if rest == ["releases"] and method == "POST":
                if s["release"]:
                    return self.reply(422, {"message": "already_exists"})
                s["release"] = {"id": 7, "tag_name": json.loads(data)["tag_name"],
                                "upload_url": f"http://127.0.0.1:{port}/repos/u/r/releases/7/assets{{?name,label}}"}
                return self.reply(201, s["release"])
            if rest == ["releases", "7"] and method == "PATCH":
                return self.reply(200, s["release"])
            if rest == ["releases", "7", "assets"]:
                q = parse_qs(url.query)
                if method == "GET":
                    page, n = int(q["page"][0]), int(q["per_page"][0])
                    return self.reply(200, s["assets"][(page - 1) * n:page * n])
                if any(a["name"] == q["name"][0] for a in s["assets"]):
                    return self.reply(422, {"message": "already_exists"})
                s["n"] += 1
                s["files"][s["n"]] = data
                s["assets"].append({"id": s["n"], "name": q["name"][0], "state": "uploaded", "size": len(data)})
                return self.reply(201, s["assets"][-1])
            if rest[:2] == ["releases", "assets"]:
                i = int(rest[2])
                if method == "DELETE":
                    s["assets"][:] = [a for a in s["assets"] if a["id"] != i]
                    return self.reply(204)
                return self.reply(302, Location=f"http://localhost:{port}/storage/{i}")    # another host name
        self.reply(404, {})

    do_GET = do_POST = do_PATCH = do_DELETE = handle_any


def serve(port=0):
    srv = ThreadingHTTPServer(("", port), Handler)
    srv.state = {"release": None, "assets": [], "files": {}, "n": 0, "fail": 0, "calls": [], "lock": threading.Lock()}
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    serve(int(sys.argv[1]))
    threading.Event().wait()
