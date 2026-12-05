"""Transport guards require no GPU libraries or WebKnossos token."""
import unittest
from webknossos_connection import secure_wk_url


class Connections(unittest.TestCase):
    def test_https_and_forward(self):
        for url in ["http://127.0.0.1:18080", "http://localhost:18080", "http://[::1]:18080",
                    "https://webknossos.example.org", "https://webknossos.example.org:8443"]:
            self.assertEqual(secure_wk_url(url), url)

    def test_reject_before_credentials(self):
        for url in ["http://dl.ash2txt.org:8080", "http://192.168.1.2:8080",
                    "http://localhost.evil:8080", "http://127.0.0.1.evil:8080",
                    "http://0.0.0.0:8080", "https://", "ftp://host", "//host",
                    "https://user:secret@host", "https://host:wrong", "https://host/#fragment"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                secure_wk_url(url)


if __name__ == "__main__":
    unittest.main()
