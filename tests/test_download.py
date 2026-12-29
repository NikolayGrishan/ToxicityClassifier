import hashlib, io, os, tempfile, unittest, zipfile
from pathlib import Path
from unittest.mock import patch, Mock
from urllib.error import URLError, HTTPError
from src.ml import model_download as m

def meta(b):
    return {'size': len(b), 'sha256': hashlib.sha256(b).hexdigest()}

def package(name='weights'):
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w') as z:
        z.writestr(name, b'fake')
    return b.getvalue()

class Install(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / 'model'
        self.payload = package()
        self.spec = dict(m.SPEC, files={'weights': meta(b'fake')}, archive=meta(self.payload))
        self.client = Mock()
        self.client.open.return_value = io.BytesIO(self.payload)
        for ctx in (patch.object(m, 'DEST', self.dest), patch.object(m, 'SPEC', self.spec), patch.object(m, 'build_opener', return_value=self.client), patch.object(m.time, 'sleep'), patch.dict(os.environ, TOXIC_V9_DIR='')):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_release_url(self):
        m.ensure_model()
        url = ('https://github.com/NikolayGrishan/ToxicityClassifier/'
               'releases/download/v0.9.0-rc.1/rubert-v9.zip')
        self.client.open.assert_called_once_with(url, timeout=30)

    def test_download_progress_and_offline(self):
        events = []
        self.assertEqual(m.ensure_model(lambda *x: events.append(x)), self.dest)
        self.assertEqual(events[-1], (len(self.payload),) * 2)
        m.ensure_model()
        self.client.open.assert_called_once()

    def test_repair(self):
        self.dest.mkdir()
        (self.dest / 'weights').write_bytes(b'fail')
        self.assertTrue(m.valid(m.ensure_model()))

    def test_bad_hash_preserves_old(self):
        self.dest.mkdir()
        (self.dest / 'weights').write_bytes(b'fail')
        self.spec['archive']['sha256'] = 'bad'
        self.assertRaises(m.ModelError, m.ensure_model)
        self.assertEqual((self.dest / 'weights').read_bytes(), b'fail')

    def test_inner_hash(self):
        self.spec['files']['weights'] = meta(b'fail')
        self.assertRaises(m.ModelError, m.ensure_model)
        self.assertFalse(self.dest.exists())

    def test_path(self):
        b = package('../outside')
        self.spec['archive'] = meta(b)
        self.client.open.return_value = io.BytesIO(b)
        self.assertRaises(m.ModelError, m.ensure_model)
        self.assertFalse(self.dest.exists())

    def test_retry(self):
        self.client.open.side_effect = [io.BytesIO(b'x'), URLError('offline'), io.BytesIO(self.payload)]
        self.assertTrue(m.valid(m.ensure_model()))
        self.assertEqual(self.client.open.call_count, 3)

    def test_no_network(self):
        self.client.open.side_effect = URLError('offline')
        self.assertRaises(m.ModelError, m.ensure_model)
        self.assertEqual(self.client.open.call_count, 3)

    def test_missing_release(self):
        self.client.open.side_effect = HTTPError('url', 404, 'missing', {}, None)
        self.assertRaises(m.ModelError, m.ensure_model)
        self.client.open.assert_called_once()

    def test_override(self):
        os.environ['TOXIC_V9_DIR'] = str(self.dest)
        self.assertRaises(m.ModelError, m.ensure_model)
        self.client.open.assert_not_called()

    def test_space(self):
        with patch.object(m.shutil, 'disk_usage', return_value=Mock(free=0)):
            self.assertRaises(m.ModelError, m.ensure_model)
        self.client.open.assert_not_called()

    def test_manual(self):
        path = self.dest.parent / 'file.zip'
        path.write_bytes(self.payload)
        self.assertTrue(m.valid(m.ensure_model(archive=path)))
        self.client.open.assert_not_called()
