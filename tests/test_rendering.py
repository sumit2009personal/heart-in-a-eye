import unittest

import numpy as np

from heart_eye.config import Config
from heart_eye.rendering import AsciiMapper
from heart_eye.scenes import SceneRenderer
from heart_eye.timeline import Timeline


class RenderingTests(unittest.TestCase):
    def test_ascii_mapper_shape(self) -> None:
        config = Config(grid_columns=4, grid_rows=3, render_scale=2)
        mapper = AsciiMapper(config)
        rgb = np.ones((6, 8, 3), dtype=np.float32)
        chars, colors = mapper.map(rgb)

        self.assertEqual(chars.shape, (3, 4))
        self.assertEqual(colors.shape, (3, 4, 3))
        self.assertEqual(chars.dtype.kind, "U")

    def test_scene_output_is_finite(self) -> None:
        config = Config(grid_columns=8, grid_rows=6, render_scale=1, star_count=20)
        renderer = SceneRenderer(config)
        state = Timeline(config.duration).sample(10.0)
        rgb = renderer.render(state, 1.0 / 60.0)

        self.assertEqual(rgb.shape, (6, 8, 3))
        self.assertTrue(np.isfinite(rgb).all())
        self.assertGreaterEqual(float(rgb.min()), 0.0)
        self.assertLessEqual(float(rgb.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
