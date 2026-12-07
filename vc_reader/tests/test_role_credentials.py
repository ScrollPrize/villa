"""AWS role credentials, as a pod gets them: IRSA's web identity token exchanged at STS,
and the container credentials endpoint (EKS Pod Identity, ECS). Local servers play STS,
the container endpoint and S3; S3 checks every request's signature."""

import datetime
import http.server
import json
import pickle
import re
import threading
import urllib.parse
import uuid

import pytest

from test_zarr_writer_s3 import FakeS3
from vc_reader.reader import ObjectStore
from vc_reader.reader.auth import resolve_access

SECRET = "role-secret"


def _serve(handler):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


class RecordingS3(FakeS3):
    """FakeS3 that also records the access key and session token of each signed request."""

    def _authorized(self):
        credential = re.search(r"Credential=([^/]+)/", self.headers.get("Authorization", ""))
        self.signed.append((credential and credential.group(1), self.headers.get("x-amz-security-token")))
        return super()._authorized()


class Issuer:
    """Hands out keys like STS: role-1/token-1, role-2/token-2, ..., each valid for `lifetime`."""

    def __init__(self):
        self.lifetime = datetime.timedelta(hours=1)
        self.refuse = False
        self.requests = []

    def issue(self):
        n = len(self.requests)
        expires = datetime.datetime.now(datetime.timezone.utc) + self.lifetime
        return f"role-{n}", f"token-{n}", expires.strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeSts(http.server.BaseHTTPRequestHandler):
    issuer: Issuer

    def log_message(self, *args):
        pass

    def _respond(self, status, body):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        form = dict(urllib.parse.parse_qsl(self.rfile.read(int(self.headers["Content-Length"])).decode()))
        assert form["Action"] == "AssumeRoleWithWebIdentity" and form["RoleSessionName"]
        self.issuer.requests.append((form["RoleArn"], form["WebIdentityToken"]))
        if self.issuer.refuse:
            return self._respond(400, b"<ErrorResponse><Error><Code>InvalidIdentityToken</Code>"
                                      b"<Message>Token expired</Message></Error></ErrorResponse>")
        key, token, expires = self.issuer.issue()
        self._respond(200, (
            "<AssumeRoleWithWebIdentityResponse><AssumeRoleWithWebIdentityResult><Credentials>"
            f"<AccessKeyId>{key}</AccessKeyId><SecretAccessKey>{SECRET}</SecretAccessKey>"
            f"<SessionToken>{token}</SessionToken><Expiration>{expires}</Expiration>"
            "</Credentials></AssumeRoleWithWebIdentityResult></AssumeRoleWithWebIdentityResponse>").encode())


class FakeContainerEndpoint(http.server.BaseHTTPRequestHandler):
    issuer: Issuer

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.issuer.requests.append((self.path, self.headers.get("Authorization")))
        key, token, expires = self.issuer.issue()
        body = json.dumps({"AccessKeyId": key, "SecretAccessKey": SECRET, "Token": token, "Expiration": expires}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def servers(monkeypatch, tmp_path):
    for variable in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
                     "AWS_DEFAULT_PROFILE", "AWS_ROLE_ARN", "AWS_WEB_IDENTITY_TOKEN_FILE", "AWS_ROLE_SESSION_NAME",
                     "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "AWS_CONTAINER_CREDENTIALS_FULL_URI",
                     "AWS_CONTAINER_AUTHORIZATION_TOKEN", "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
                     "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL_STS", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    issuer = Issuer()
    s3 = type("Handler", (RecordingS3,), {"objects": {}, "secret": SECRET, "fail_puts": [], "methods": [], "signed": []})
    running = [_serve(s3), _serve(type("Sts", (FakeSts,), {"issuer": issuer})),
               _serve(type("Container", (FakeContainerEndpoint,), {"issuer": issuer}))]
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", running[0][2])
    yield s3, issuer, running[1][2], running[2][2]
    for server, thread, _ in running:
        server.shutdown()
        thread.join()


@pytest.fixture
def web_identity(servers, monkeypatch, tmp_path):
    """IRSA's environment: a role (unique per test: keys are shared per process and role) and its token file."""
    s3, issuer, sts, _ = servers
    role = f"arn:aws:iam::123456789012:role/test-{uuid.uuid4().hex}"
    token_file = tmp_path / "token"
    token_file.write_text("jwt-1\n")
    monkeypatch.setenv("AWS_ROLE_ARN", role)
    monkeypatch.setenv("AWS_WEB_IDENTITY_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("AWS_ENDPOINT_URL_STS", sts)
    return s3, issuer, role, token_file


def test_web_identity_keys_sign_requests(web_identity):
    s3, issuer, role, _ = web_identity
    store = ObjectStore("s3://bucket/x", auth="aws")
    store.write("a", b"1")
    assert store.read("a") == b"1"
    assert issuer.requests == [(role, "jwt-1")]
    assert set(s3.signed) == {("role-1", "token-1")}
    assert "AWS environment" in repr(resolve_access("s3://bucket/x"))


def test_role_keys_are_renewed_before_they_expire(web_identity):
    s3, issuer, role, token_file = web_identity
    issuer.lifetime = datetime.timedelta(minutes=1)  # inside the renewal margin: every request renews
    store = ObjectStore("s3://bucket/x", auth="aws")
    token_file.write_text("jwt-2")  # the kubelet replaced the token
    store.write("a", b"1")
    assert store.read("a") == b"1"
    assert issuer.requests[0] == (role, "jwt-1") and issuer.requests[-1] == (role, "jwt-2")
    used = [key for key, _ in s3.signed]
    assert len(set(used)) == len(used) >= 2, "every request signed with keys fetched for it"


def test_keys_valid_for_long_are_fetched_once_per_process(web_identity):
    s3, issuer, _, _ = web_identity
    for name in "abc":
        ObjectStore("s3://bucket/x", auth="aws").write(name, b"1")
    access = pickle.loads(pickle.dumps(resolve_access("s3://bucket/x", "aws")))
    assert ObjectStore("s3://bucket/x", auth=access).read("a") == b"1"
    assert len(issuer.requests) == 1
    assert set(s3.signed) == {("role-1", "token-1")}


def test_a_failed_renewal_keeps_keys_that_still_work(web_identity):
    s3, issuer, _, _ = web_identity
    issuer.lifetime = datetime.timedelta(minutes=2)  # renewal due, keys not yet expired
    store = ObjectStore("s3://bucket/x", auth="aws")
    issuer.refuse = True
    store.write("a", b"1")
    assert store.read("a") == b"1"
    assert len(issuer.requests) >= 2
    assert {key for key, _ in s3.signed} == {"role-1"}


def test_sts_refusal_is_a_permission_error(web_identity):
    _, issuer, _, _ = web_identity
    issuer.refuse = True
    with pytest.raises(PermissionError, match="InvalidIdentityToken"):
        resolve_access("s3://bucket/x", "aws")


def test_environment_keys_come_before_a_role(web_identity, monkeypatch):
    s3, issuer, _, _ = web_identity
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fixed")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    ObjectStore("s3://bucket/x", auth="aws").write("a", b"1")
    assert issuer.requests == []
    assert set(s3.signed) == {("fixed", None)}


def test_open_data_is_never_signed_with_a_role(web_identity):
    _, issuer, _, _ = web_identity
    assert resolve_access("s3://vesuvius-challenge-open-data/PHerc0332/x.zarr").kind == "anonymous"
    assert issuer.requests == []


def test_container_credentials(servers, monkeypatch, tmp_path):
    s3, issuer, _, container = servers
    token_file = tmp_path / "pod-identity-token"
    token_file.write_text("pod-token\n")
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", container + "/v1/credentials")
    monkeypatch.setenv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", str(token_file))
    store = ObjectStore("s3://bucket/x", auth="aws")
    store.write("a", b"1")
    assert store.read("a") == b"1"
    assert issuer.requests == [("/v1/credentials", "pod-token")]
    assert set(s3.signed) == {("role-1", "token-1")}


def test_container_credentials_over_plain_http_only_from_link_local_or_this_machine(servers, monkeypatch):
    _, issuer, _, _ = servers
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://example.com/credentials")
    monkeypatch.setenv("AWS_CONTAINER_AUTHORIZATION_TOKEN", "secret-token")
    with pytest.raises(PermissionError, match="plain HTTP"):
        resolve_access("s3://bucket/x", "aws")
    assert issuer.requests == []
