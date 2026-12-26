import json

import pytest


@pytest.fixture
def vc3d_cache(tmp_path, monkeypatch):
    """A private VC3D configuration whose global cache root (cache.json) is a fresh temporary directory: tools never
    take their own cache directory, so a test isolates its remote cache through the global configuration."""
    config = tmp_path / 'vc3d-config'
    root = tmp_path / 'vc3d-cache'
    config.mkdir()
    (config / 'cache.json').write_text(json.dumps({'version': 1, 'root': str(root)}))
    monkeypatch.setenv('VC3D_CONFIG_DIR', str(config))
    return root
