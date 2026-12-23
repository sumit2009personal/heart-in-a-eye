import unittest

from heart_eye.timeline import Timeline


class TimelineTests(unittest.TestCase):
    def test_eye_opens_and_blinks(self) -> None:
        timeline = Timeline(duration=22.0)
        closed = timeline.sample(0.0)
        open_eye = timeline.sample(3.0)
        blink = timeline.sample(4.65)

        self.assertLess(closed.eye_open, 0.1)
        self.assertGreater(open_eye.eye_open, 0.95)
        self.assertGreater(blink.blink, 0.3)

    def test_portal_and_heart_morph(self) -> None:
        timeline = Timeline(duration=22.0)
        early = timeline.sample(7.35)
        portal = timeline.sample(11.85)
        heart = timeline.sample(15.35)

        self.assertLess(early.portal, 0.5)
        self.assertGreater(portal.portal, 0.95)
        self.assertGreater(heart.heart, 0.95)

    def test_intro_reveals_before_main_animation(self) -> None:
        timeline = Timeline(duration=22.0)
        start = timeline.sample(0.0)
        middle = timeline.sample(0.7)
        complete = timeline.sample(1.35)

        self.assertEqual(start.intro, 0.0)
        self.assertGreater(middle.intro, 0.0)
        self.assertLess(middle.intro, 1.0)
        self.assertEqual(complete.intro, 1.0)
        self.assertEqual(complete.eye_open, 0.0)

    def test_pupil_motion_is_damped(self) -> None:
        timeline = Timeline(duration=22.0)
        timeline.sample(3.53, dt=0.016)
        first = timeline.sample(3.55, dt=0.016)
        second = timeline.sample(3.566, dt=0.016)

        self.assertGreater(first.gaze_x, 0.0)
        self.assertLess(second.gaze_x - first.gaze_x, 0.01)

    def test_heart_scale_tracks_pupil_zoom(self) -> None:
        timeline = Timeline(duration=22.0)
        start = timeline.sample(6.65)
        middle = timeline.sample(8.60)
        complete = timeline.sample(10.55)

        self.assertAlmostEqual(start.heart_scale, 0.17 * 0.18)
        self.assertGreater(middle.heart_scale, start.heart_scale)
        self.assertGreater(complete.heart_scale, middle.heart_scale)
        self.assertAlmostEqual(complete.heart_scale, 0.17)
        self.assertAlmostEqual(
            middle.heart_scale,
            0.17 * (0.18 + 0.82 * middle.zoom),
        )


if __name__ == "__main__":
    unittest.main()
