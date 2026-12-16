"""原始 Z16 身份门的跨平台读图检查，不运行空间算法。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from runtime import IntegrationRuntime


class SourceDepthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.path = self.base / 'depth.png'
        self.original = np.array([[0, 123], [65535, 9]], dtype=np.uint16)
        self.spec = {'depth': {'png': self.path.name}}

    def packet(self, pixels=None, source=None):
        return SimpleNamespace(depth_z16=self.original if pixels is None else pixels,
                               meta={'source': {'depth_path': str(self.path) if source is None else source}})

    def matches(self, packet=None):
        return IntegrationRuntime._source_depth_matches(
            self.packet() if packet is None else packet, self.spec, self.base)

    def test_real_png_i_and_i16_decode(self):
        # 同一原 Z16 在 Pillow 版本/平台上可能出现 I/int32 或 I;16/uint16。
        frozen = Path(__file__).resolve().parents[1] / (
            'spatial_check/results/closed-boundary-20261110/round5-full-regression/f1.png')
        with Image.open(frozen) as image:
            self.assertEqual(image.format, 'PNG')
            self.assertIn(image.mode, ('I', 'I;16'))
            pixels = np.asarray(image)
        self.path.write_bytes(frozen.read_bytes())
        self.assertTrue(self.matches(self.packet(pixels.astype(np.uint16))))
        Image.fromarray(self.original).save(self.path)
        with Image.open(self.path) as image:
            self.assertEqual(image.mode, 'I;16')
        self.assertTrue(self.matches())

    def test_wrong_format_pixels_packet_and_source_rejected(self):
        Image.fromarray(self.original).save(self.path)
        self.assertFalse(self.matches(self.packet(self.original.astype(np.int32))))
        altered = self.original.copy()
        altered[0, 1] += 1
        self.assertFalse(self.matches(self.packet(altered)))
        self.assertFalse(self.matches(self.packet(source=str(self.base / 'other.png'))))
        Image.fromarray(self.original.astype(np.uint8)).save(self.path)
        self.assertFalse(self.matches())
        Image.fromarray(np.stack([self.original] * 3, axis=-1).astype(np.uint8)).save(self.path)
        self.assertFalse(self.matches())
        Image.fromarray(self.original).save(self.path, format='TIFF')
        self.assertFalse(self.matches())

    def test_negative_and_overflow_never_truncate_into_z16(self):
        self.path.write_bytes(b'fake image for range gate')

        class Decoded:
            format = 'PNG'
            mode = 'I'

            def __init__(self, pixels):
                self.pixels = pixels

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __array__(self, dtype=None, copy=None):
                return self.pixels

        for value in (-1, 65536):
            with self.subTest(value=value):
                pixels = self.original.astype(np.int32)
                pixels[0, 1] = value
                with patch('runtime.Image.open', return_value=Decoded(pixels)):
                    self.assertFalse(self.matches())


if __name__ == '__main__':
    unittest.main()
