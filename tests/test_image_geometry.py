# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Extreme aspect-ratio reference images keep a one-pixel fitted side."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from inference.pipeline.references import _contain_size, prepare_reference_image


class ContainSizeTest(unittest.TestCase):
    def test_extreme_aspect_keeps_one_pixel(self):
        self.assertEqual(_contain_size(10000, 1, 2048, 512), (2048, 1))
        self.assertEqual(_contain_size(1, 10000, 512, 2048), (1, 2048))

    def test_normal_aspect_unchanged(self):
        self.assertEqual(_contain_size(1920, 1080, 1360, 768), (1360, 765))
        self.assertEqual(_contain_size(800, 600, 1200, 896), (1195, 896))

    def test_prepare_extreme_reference_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            for size, shape in (((10000, 1), (1, 512, 2048, 3)), ((1, 10000), (1, 2048, 512, 3))):
                path = Path(tmp) / f"{size[0]}x{size[1]}.png"
                Image.new("RGB", size, (255, 0, 0)).save(path)
                self.assertEqual(prepare_reference_image(path).shape, shape)


if __name__ == "__main__":
    unittest.main()
