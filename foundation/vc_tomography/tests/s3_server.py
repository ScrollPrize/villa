"""A local HTTP server that answers like a public S3 bucket whose keys are the files below a folder: ListObjectsV2
(delimiter "/", pages of a few entries, URL-encoded keys) and GET with or without a byte range. Run by
helpers.s3_server: `python s3_server.py ROOT PAGE LOG [DELAY]` prints its port, then serves until it is terminated;
every file request is appended to LOG as a JSON line [path, Range header or null], and answered after DELAY seconds
(a slow connection)."""
import http.server
import json
import os
import sys
import threading
import time
import urllib.parse
from xml.sax.saxutils import escape

ROOT, PAGE, LOG = sys.argv[1], int(sys.argv[2]), sys.argv[3]
DELAY = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
lock = threading.Lock()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, status, body, kind="application/octet-stream", extra=()):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(url.query)
        if "list-type" in query:
            prefix = query.get("prefix", [""])[0]
            folder = os.path.join(ROOT, prefix)
            names = sorted(os.listdir(folder)) if os.path.isdir(folder) and (not prefix or prefix.endswith("/")) else []
            start = int(query.get("continuation-token", ["0"])[0])
            quote = lambda key: escape(urllib.parse.quote(key, safe="/"))
            items = []
            for name in names[start:start + PAGE]:
                path = os.path.join(folder, name)
                if os.path.isdir(path):
                    items.append(f"<CommonPrefixes><Prefix>{quote(prefix + name + '/')}</Prefix></CommonPrefixes>")
                else:
                    st = os.stat(path)
                    items.append(f"<Contents><Key>{quote(prefix + name)}</Key><Size>{st.st_size}</Size>"
                                 f"<ETag>&quot;{st.st_size}-{st.st_mtime_ns}&quot;</ETag><LastModified>2025-05-10T00:00:00.000Z</LastModified></Contents>")
            more = start + PAGE < len(names)
            body = ("<?xml version=\"1.0\" encoding=\"UTF-8\"?><ListBucketResult><Name>test</Name>"
                    f"<Prefix>{quote(prefix)}</Prefix><KeyCount>{len(items)}</KeyCount><MaxKeys>{PAGE}</MaxKeys><Delimiter>/</Delimiter>"
                    f"<EncodingType>url</EncodingType><IsTruncated>{'true' if more else 'false'}</IsTruncated>"
                    + (f"<NextContinuationToken>{start + PAGE}</NextContinuationToken>" if more else "") + "".join(items) + "</ListBucketResult>")
            return self._send(200, body.encode(), "application/xml")
        path = os.path.join(ROOT, urllib.parse.unquote(url.path).lstrip("/"))
        given = self.headers.get("Range")
        with lock, open(LOG, "a") as log:
            log.write(json.dumps([urllib.parse.unquote(url.path), given]) + "\n")
        if DELAY:
            time.sleep(DELAY)
        if not os.path.isfile(path):
            return self._send(404, b"<Error><Code>NoSuchKey</Code></Error>", "application/xml")
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if given is None:
                return self._send(200, f.read())
            a, b = given.split("=")[1].split("-")
            a, b = int(a), min(int(b), size - 1)
            f.seek(a)
            st = os.fstat(f.fileno())
            return self._send(206, f.read(b - a + 1), extra=(("Content-Range", f"bytes {a}-{b}/{size}"),
                                                             ("ETag", f'"{st.st_size}-{st.st_mtime_ns}"')))


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
server.daemon_threads = True
print(server.server_address[1], flush=True)
server.serve_forever()
