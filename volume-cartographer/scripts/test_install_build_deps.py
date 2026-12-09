"""Exercise distribution/profile/agent guards using fake commands; never provision."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).with_name('install_build_deps.sh').resolve()


class Profiles(unittest.TestCase):
    def run_profile(self, distro, profile, agent='0', allow='0', have_ca=True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bindir = root / 'bin'
            bindir.mkdir()
            log = root / 'calls'
            release = root / 'os-release'
            release.write_text(f'ID={distro}\n')
            mock = '''#!/bin/bash
printf '%s\\n' "$(basename "$0") $*" >> "$VC_TEST_LOG"
case "$(basename "$0")" in
sudo) exec "$@" ;;
uname) if [[ "$1" == -s ]]; then echo Linux; else echo x86_64; fi ;;
unzip) mkdir -p "$4/aws"; printf '#!/bin/bash\\necho aws-install >> "$VC_TEST_LOG"\\n' > "$4/aws/install"; chmod +x "$4/aws/install" ;;
esac
'''
            for name in ['apt-get', 'add-apt-repository', 'sudo', 'uname', 'curl', 'unzip', 'ln']:
                p = bindir / name
                p.write_text(mock)
                p.chmod(0o755)
            apt_root = root / 'apt'
            (apt_root / 'sources.list.d').mkdir(parents=True)
            (apt_root / 'sources.list').write_text('deb http://deb.debian.org/debian stable main\n')
            (apt_root / 'sources.list.d/ubuntu.sources').write_text(
                'Types: deb\nURIs: http://archive.ubuntu.com/ubuntu https://security.ubuntu.com/ubuntu\n')
            (apt_root / 'blacksmith-ubuntu-mirrors.txt').write_text('http://archive.ubuntu.com/ubuntu\n')
            local_sources = apt_root / 'sources.list.d/local.list'
            local_sources.write_text('deb http://127.0.0.1:8000 stable main\n'
                                     'deb http://localhost:8000 stable main\n'
                                     'deb http://[::1]:8000 stable main\n')
            ca_bundle = root / 'ca.pem'
            if have_ca:
                ca_bundle.write_text('test trust store; APT is mocked\n')
            env = dict(os.environ, VC_APT_ROOT=str(apt_root), VC_CA_BUNDLE=str(ca_bundle), PATH=f'{bindir}:/usr/bin:/bin', VC_OS_RELEASE_FILE=str(release),
                       VC_TEST_LOG=str(log), AGENTS_AGENT_MODE=agent, AGENTS_ALLOW_INSTALL=allow)
            result = subprocess.run(['bash', str(SCRIPT), profile], env=env, capture_output=True, text=True)
            if result.returncode == 0:
                for source in [apt_root / 'sources.list', apt_root / 'sources.list.d/ubuntu.sources',
                               apt_root / 'blacksmith-ubuntu-mirrors.txt']:
                    self.assertNotIn('http://', source.read_text())
                self.assertIn('Error-Mode "any"', (apt_root / 'apt.conf.d/80vc-https').read_text())
                self.assertIn(f'CaInfo "{ca_bundle}"', (apt_root / 'apt.conf.d/80vc-https').read_text())
                self.assertEqual(local_sources.read_text().count('http://'), 3)
            return result, log.read_text() if log.exists() else ''

    def test_minimal(self):
        for distro in ['debian', 'ubuntu']:
            with self.subTest(distro=distro):
                result, log = self.run_profile(distro, 'minimal-build')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('libceres-dev', log)
                self.assertIn('libblosc2-dev', log)
                self.assertIn('libconcurrentqueue-dev', log)
                self.assertEqual('add-apt-repository -y universe' in log, distro == 'ubuntu')
                self.assertNotIn('curl ', log)
                self.assertNotIn('flang-21', log)

    def test_https_only(self):
        result, log = self.run_profile('ubuntu', 'https-apt', '1', '1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('apt-get', log)
        self.assertNotIn('curl ', log)

    def test_missing_trust_store(self):
        result, log = self.run_profile('ubuntu', 'https-apt', have_ca=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('CA trust store', result.stderr)
        self.assertNotIn('apt-get', log)

    def test_ci(self):
        result, log = self.run_profile('ubuntu', 'ci-tooling', '1', '1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('flang-21', log)
        self.assertIn('awscli-exe-linux-x86_64.zip', log)
        self.assertIn('aws-install', log)

    def test_guards(self):
        for args in [('debian', 'unknown'), ('fedora', 'minimal-build'),
                     ('ubuntu', 'minimal-build', '1')]:
            with self.subTest(args=args):
                result, log = self.run_profile(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('apt-get', log)
                self.assertNotIn('curl ', log)


if __name__ == '__main__':
    unittest.main()
