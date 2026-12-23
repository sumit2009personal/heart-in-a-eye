from dataclasses import dataclass
from math import sin


def smoothstep(a: float, b: float, x: float) -> float:
    if b == a:
        return 0.0 if x < a else 1.0
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease(value: float) -> float:
    value = min(max(value, 0.0), 1.0)
    return value * value * (3.0 - 2.0 * value)


def blink_curve(t: float, at: float) -> float:
    d = t - at
    if d < 0.0 or d > 0.40:
        return 0.0
    if d < 0.10:
        return ease(d / 0.10)
    if d < 0.15:
        return 1.0
    return 1.0 - ease((d - 0.15) / 0.25)


def interpolate_keyframes(t: float, keyframes: tuple[tuple[float, float, float], ...]) -> tuple[float, float]:
    if t <= keyframes[0][0]:
        return keyframes[0][1], keyframes[0][2]
    if t >= keyframes[-1][0]:
        return keyframes[-1][1], keyframes[-1][2]

    for (t0, x0, y0), (t1, x1, y1) in zip(keyframes, keyframes[1:]):
        if t <= t1:
            k = ease((t - t0) / (t1 - t0))
            return x0 + (x1 - x0) * k, y0 + (y1 - y0) * k

    return keyframes[-1][1], keyframes[-1][2]


@dataclass(frozen=True)
class SceneState:
    scene_time: float
    intro: float
    eye_open: float
    blink: float
    gaze_x: float
    gaze_y: float
    zoom: float
    portal: float
    heart: float
    heart_scale: float
    nebula: float
    stars: float
    space_fill: float
    pulse: float


class Timeline:
    GAZE = (
        (0.0, 0.0, 0.0),
        (2.2, 0.10, 0.04),
        (3.8, -0.14, 0.02),
        (4.8, 0.06, -0.04),
        (5.8, 0.0, 0.0),
        (7.2, 0.0, 0.0),
    )

    def __init__(
        self,
        duration: float = 22.0,
        intro_duration: float = 1.35,
    ) -> None:
        self.duration = duration
        self.intro_duration = intro_duration
        self.gaze_x = 0.0
        self.gaze_y = 0.0
        self.gaze_vx = 0.0
        self.gaze_vy = 0.0
        self.last_elapsed = 0.0
        self.initialized = False

    def reset(self) -> None:
        self.gaze_x = 0.0
        self.gaze_y = 0.0
        self.gaze_vx = 0.0
        self.gaze_vy = 0.0
        self.last_elapsed = 0.0
        self.initialized = False

    def sample(
        self,
        elapsed: float,
        pointer: tuple[float, float] = (0.0, 0.0),
        dt: float | None = None,
    ) -> SceneState:
        t = elapsed % self.duration
        if elapsed < self.last_elapsed:
            self.reset()

        intro = smoothstep(0.05, self.intro_duration, t)
        main_time = max(0.0, t - self.intro_duration)
        blink = blink_curve(main_time, 3.1)
        eye_open = smoothstep(0.35, 1.65, main_time) * (1.0 - 0.985 * blink)
        target_x, target_y = interpolate_keyframes(main_time, self.GAZE)

        pointer_strength = 1.0 - smoothstep(5.2, 7.2, main_time)
        target_x += pointer[0] * 0.055 * pointer_strength
        target_y += pointer[1] * 0.045 * pointer_strength

        if not self.initialized:
            self.gaze_x = target_x
            self.gaze_y = target_y
            self.initialized = True
        else:
            step = min(max(dt if dt is not None else elapsed - self.last_elapsed, 0.0), 0.05)
            spring = 35.0
            damping = 9.0
            ax = (target_x - self.gaze_x) * spring - self.gaze_vx * damping
            ay = (target_y - self.gaze_y) * spring - self.gaze_vy * damping
            self.gaze_vx += ax * step
            self.gaze_vy += ay * step
            self.gaze_x += self.gaze_vx * step
            self.gaze_y += self.gaze_vy * step

        self.last_elapsed = elapsed
        zoom = smoothstep(5.3, 9.2, main_time)
        portal = smoothstep(7.1, 10.1, main_time)
        heart = smoothstep(9.2, 13.2, main_time)
        heart_scale = 0.17 * (0.18 + 0.82 * zoom)
        nebula = smoothstep(8.2, 11.0, main_time)
        stars = smoothstep(7.8, 10.6, main_time)
        space_fill = smoothstep(10.2, 12.2, main_time)
        pulse = 1.0 + 0.035 * sin(main_time * 2.4) * heart

        return SceneState(
            scene_time=t,
            intro=intro,
            eye_open=eye_open,
            blink=blink,
            gaze_x=self.gaze_x,
            gaze_y=self.gaze_y,
            zoom=zoom,
            portal=portal,
            heart=heart,
            heart_scale=heart_scale,
            nebula=nebula,
            stars=stars,
            space_fill=space_fill,
            pulse=pulse,
        )
