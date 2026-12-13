"""R2: classify provider endpoints as local (loopback / configured) or cloud."""
import unittest

from hermes_pii.routing import is_local_base_url, parse_local_hosts


class RoutingTests(unittest.TestCase):
    def test_loopback_endpoints_are_local(self):
        for url in (
            "http://localhost:1235/v1", "http://LOCALHOST:8080", "https://localhost/v1",
            "http://127.0.0.1:11434/v1", "http://127.8.9.10/v1", "http://[::1]:8000/v1",
            "localhost:1235/v1", "http://localhost.:1235/v1",
        ):
            with self.subTest(url=url):
                self.assertTrue(is_local_base_url(url))

    def test_cloud_missing_and_unparseable_endpoints_are_cloud(self):
        for url in (
            "https://api.anthropic.com", "https://openrouter.ai/api/v1", "http://localhost.evil.example/v1",
            "http://127.0.0.1.nip.io/v1", "http://10.1.2.3/v1", "http://[::ffff:8.8.8.8]/v1",
            "", None, "   ", "not a url at all", "http://", "http://[::1", 42, b"http://localhost",
            "http://user@:80/",
        ):
            with self.subTest(url=url):
                self.assertFalse(is_local_base_url(url))

    def test_configured_local_hosts_names_ips_and_cidrs(self):
        hosts = parse_local_hosts(["gpu-box.lan", "192.168.1.50", "10.0.0.0/8", "fd00::/8", 7, "bad/cidr/x"])
        self.assertTrue(is_local_base_url("http://GPU-BOX.lan:1234/v1", hosts))
        self.assertTrue(is_local_base_url("http://192.168.1.50:1234/v1", hosts))
        self.assertTrue(is_local_base_url("http://10.20.30.40/v1", hosts))
        self.assertTrue(is_local_base_url("http://[fd00::1]/v1", hosts))
        self.assertFalse(is_local_base_url("http://192.168.1.51/v1", hosts))
        self.assertFalse(is_local_base_url("http://gpu-box.lan.example.com/v1", hosts))

    def test_parse_local_hosts_tolerates_bad_settings(self):
        for value in (None, "", 5, {"a": 1}):
            with self.subTest(value=value):
                self.assertEqual(parse_local_hosts(value), ())
        self.assertTrue(is_local_base_url("http://box.lan/v1", parse_local_hosts("box.lan")))


if __name__ == "__main__":
    unittest.main()
