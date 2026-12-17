"""A local HTTP server that answers like a public S3 bucket whose keys are the files below a folder: ListObjectsV2
(delimiter "/", pages of a few entries, URL-encoded keys) and GET with or without a byte range. Run by
helpers.s3_server: `python s3_server.py ROOT PAGE LOG [DELAY [BUCKET KEY_LIFE]]` prints its port, then serves until it
is terminated; every file request is appended to LOG as a JSON line [path, Range header or null, access key id or
null], and answered after DELAY seconds (a slow connection).

With BUCKET it is a private bucket of that name, addressed path-style (http://127.0.0.1:PORT/BUCKET/key, as through
AWS_ENDPOINT_URL_S3): every request must carry an AWS Signature Version 4 made with keys it issued, else 403. It
issues them as STS does to a Kubernetes service account (POST / Action=AssumeRoleWithWebIdentity, as through
AWS_ENDPOINT_URL_STS): new keys at each call, each valid for KEY_LIFE seconds; requests signed with expired keys get
400 ExpiredToken. Each STS call is logged as ["sts", RoleArn, access key id issued]."""
import datetime
import hashlib
import hmac
import http.server
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from xml.sax.saxutils import escape

ROOT, PAGE, LOG = sys.argv[1], int(sys.argv[2]), sys.argv[3]
DELAY = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
BUCKET = sys.argv[5] if len(sys.argv) > 5 else ""
KEY_LIFE = float(sys.argv[6]) if len(sys.argv) > 6 else 3600.0
lock = threading.Lock()
issued = {}  # access key id -> (secret, session token, expiry)


def _signature(request, secret):
    """the AWS Signature Version 4 of the request, made with `secret`"""
    authorization = request.headers["Authorization"]
    # as S3 does: the canonical headers are the signed ones by their lowercase names, sorted (a client that signs
    # "Range" as such does not match)
    names = sorted(n.lower() for n in re.search(r"SignedHeaders=([^,]+)", authorization).group(1).split(";"))
    credential = re.search(r"Credential=[^/]+/(\d+)/([^/]+)/", authorization)
    day, region = credential.group(1), credential.group(2)
    path, _, query = request.path.partition("?")
    pairs = sorted(urllib.parse.parse_qsl(query, keep_blank_values=True))
    canonical_query = "&".join(f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}" for k, v in pairs)
    headers = "".join(f"{name}:{request.headers[name].strip()}\n" for name in names)
    canonical = "\n".join([request.command, path, canonical_query, headers, ";".join(names), request.headers["x-amz-content-sha256"]])
    to_sign = "\n".join(["AWS4-HMAC-SHA256", request.headers["x-amz-date"], f"{day}/{region}/s3/aws4_request",
                         hashlib.sha256(canonical.encode()).hexdigest()])
    key = ("AWS4" + secret).encode()
    for part in (day, region, "s3", "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    return hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()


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

    def do_POST(self):
        form = urllib.parse.parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if not BUCKET or form.get("Action") != ["AssumeRoleWithWebIdentity"] or not form.get("WebIdentityToken", [""])[0]:
            return self._send(400, b"<Error><Code>InvalidAction</Code></Error>", "application/xml")
        with lock:
            key = f"ASIA{len(issued):08d}"
            issued[key] = (f"secret-{key}", f"token-{key}", time.time() + KEY_LIFE)
            with open(LOG, "a") as log:
                log.write(json.dumps(["sts", form["RoleArn"][0], key]) + "\n")
        expires = datetime.datetime.fromtimestamp(issued[key][2], datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        body = (f"<AssumeRoleWithWebIdentityResponse><AssumeRoleWithWebIdentityResult><Credentials><AccessKeyId>{key}</AccessKeyId>"
                f"<SecretAccessKey>{issued[key][0]}</SecretAccessKey><SessionToken>{issued[key][1]}</SessionToken>"
                f"<Expiration>{expires}</Expiration></Credentials></AssumeRoleWithWebIdentityResult></AssumeRoleWithWebIdentityResponse>")
        return self._send(200, body.encode(), "text/xml")

    def _signed_by(self):
        """the access key id of a valid signature (None for an unsigned request when the bucket is public), else
        the error sent"""
        if not BUCKET:
            return None, None
        authorization = self.headers.get("Authorization", "")
        found = re.search(r"Credential=([^/]+)/", authorization)
        known = issued.get(found.group(1)) if found else None
        if not known or f"Signature={_signature(self, known[0])}" not in authorization or self.headers.get("x-amz-security-token") != known[1]:
            return None, (403, b"<Error><Code>SignatureDoesNotMatch</Code></Error>")
        if time.time() > known[2]:
            return None, (400, b"<Error><Code>ExpiredToken</Code></Error>")
        return found.group(1), None

    def do_GET(self):
        signer, refused = self._signed_by()
        if refused:
            return self._send(refused[0], refused[1], "application/xml")
        if BUCKET:  # path-style: /BUCKET/key
            if self.path.split("?")[0].split("/")[1] != BUCKET:
                return self._send(404, b"<Error><Code>NoSuchBucket</Code></Error>", "application/xml")
            self.path = self.path[len(BUCKET) + 1:]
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
            log.write(json.dumps([urllib.parse.unquote(url.path), given, signer]) + "\n")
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
            return self._send(206, f.read(b - a + 1), extra=(("Content-Range", f"bytes {a}-{b}/{size}"),))


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
server.daemon_threads = True
print(server.server_address[1], flush=True)
server.serve_forever()
