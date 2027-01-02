import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from inference.pipeline.pipeline import save_video


class SaveVideoTest(unittest.TestCase):
    def test_stages_on_the_output_filesystem(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "output" / "clip.mp4"
            frames = np.zeros((2, 16, 16, 3), dtype=np.uint8)

            with patch("os.replace", wraps=os.replace) as replace:
                save_video(str(path), frames, 25)
            replace.assert_called_once()
            src, dst = replace.call_args.args
            self.assertIn(path.parent, Path(src).parents)
            self.assertEqual(Path(dst), path)
            self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_failed_rename_preserves_previous_video(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "clip.mp4"
            path.write_bytes(b"previous video")
            frames = np.zeros((2, 16, 16, 3), dtype=np.uint8)
            with patch("os.rename", side_effect=PermissionError), patch("os.replace", side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    save_video(str(path), frames, 25)
            self.assertEqual(path.read_bytes(), b"previous video")
            self.assertEqual(list(path.parent.iterdir()), [path])
