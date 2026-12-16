"""Encrypted remote WebKnossos access; HTTP is only for loopback/SSH forwards."""
from ipaddress import ip_address
from urllib.parse import urlsplit


def secure_wk_url(value):
    """argparse type and callable guard, before passing a token to the SDK."""
    url = urlsplit(value)
    try:
        loopback = url.hostname == "localhost" or ip_address(url.hostname).is_loopback
    except (ValueError, TypeError):
        loopback = False
    if (url.scheme not in ("http", "https") or not url.hostname
            or url.username is not None or url.password is not None
            or url.fragment or (url.scheme == "http" and not loopback)):
        raise ValueError("WebKnossos requires HTTPS, or HTTP on loopback through an SSH tunnel "
                         "(see README.md). Tokens must not be sent over remote HTTP.")
    # Also reject malformed ports before any network access.
    url.port
    return value.rstrip("/")
