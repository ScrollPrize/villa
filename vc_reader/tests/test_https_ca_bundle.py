"""Open an ordinary Zarr array over HTTPS with a private certificate authority."""
import functools
import http.server
import json
import shutil
import ssl
import subprocess
import threading

import pytest

from build_support import load_build

load_build(names=("_catalog", "_reader"))
from vc_reader.reader import open_zarr


def localhost_certificate(directory):
    openssl = shutil.which("openssl")
    if not openssl:
        pytest.skip("openssl is needed to generate a temporary CA")
    ca = directory / "ca.pem"
    key = directory / "server.key"
    cert = directory / "server.pem"
    extensions = directory / "cert.cnf"
    extensions.write_text(
        "[req]\ndistinguished_name=dn\n[dn]\n"
        "[ca]\nbasicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign\n"
        "[server]\nbasicConstraints=critical,CA:FALSE\nextendedKeyUsage=serverAuth\n"
        "subjectAltName=DNS:localhost,IP:127.0.0.1\n"
    )

    def run(*args):
        subprocess.run([openssl, *args], cwd=directory, check=True, capture_output=True)

    run("req", "-new", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
        "-subj", "/CN=vc_reader test CA", "-config", extensions, "-extensions", "ca",
        "-keyout", "ca.key", "-out", ca)
    run("req", "-new", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost",
        "-config", extensions, "-keyout", key, "-out", "server.csr")
    run("x509", "-req", "-in", "server.csr", "-CA", ca, "-CAkey", "ca.key",
        "-CAcreateserial", "-days", "2", "-extfile", extensions, "-extensions", "server",
        "-out", cert)
    return ca, cert, key


def test_private_ca_over_https(tmp_path, monkeypatch):
    ca, cert, key = localhost_certificate(tmp_path)
    root = tmp_path / "array"
    root.mkdir()
    (root / ".zarray").write_text(json.dumps(dict(zarr_format=2, dtype="|u1", order="C",
        shape=[2, 2], chunks=[2, 2], compressor=None, filters=None, fill_value=0)))
    (root / "0.0").write_bytes(bytes([7, 2, 9, 4]))
    for name in (
        "CURL_CA_BUNDLE", "SSL_CERT_FILE", "AWS_CA_BUNDLE", "SSL_CERT_DIR",
        "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("no_proxy", "*")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(cert, key)
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"https://127.0.0.1:{server.server_port}/"
        try:
            with pytest.raises(RuntimeError, match=r"(?i)certificate"):
                open_zarr(url, auth=None)
            for name in ("CURL_CA_BUNDLE", "SSL_CERT_FILE", "AWS_CA_BUNDLE"):
                monkeypatch.setenv(name, str(ca))
                with open_zarr(url, auth=None) as reader:
                    assert reader[...].tolist() == [[7, 2], [9, 4]]
                monkeypatch.delenv(name)
        finally:
            server.shutdown()
            thread.join()
