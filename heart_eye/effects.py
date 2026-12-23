import math
import random
from dataclasses import dataclass

import numpy as np

from .timeline import SceneState


class StarField:
    def __init__(self, count: int, seed: int) -> None:
        self.count = count
        self.rng = np.random.default_rng(seed)
        self.x = self.rng.uniform(-1.0, 1.0, count).astype(np.float32)
        self.y = self.rng.uniform(-1.0, 1.0, count).astype(np.float32)
        self.depth = self.rng.uniform(0.08, 1.0, count).astype(np.float32)
        self.brightness = (0.15 + 0.85 * self.rng.random(count) ** 3.2).astype(np.float32)
        self.phase = self.rng.uniform(0.0, math.tau, count).astype(np.float32)
        self.frequency = self.rng.uniform(1.0, 3.4, count).astype(np.float32)
        self.colors = np.stack(
            (
                0.72 + 0.28 * self.rng.random(count),
                0.78 + 0.22 * self.rng.random(count),
                0.84 + 0.16 * self.rng.random(count),
            ),
            axis=1,
        ).astype(np.float32)

    def reset(self) -> None:
        self.depth[:] = self.rng.uniform(0.08, 1.0, self.count)

    def update(self, dt: float, zoom: float) -> None:
        speed = 0.045 + 0.12 * zoom
        self.depth -= speed * dt
        dead = self.depth < 0.08
        if dead.any():
            n = int(dead.sum())
            self.depth[dead] = self.rng.uniform(0.70, 1.0, n)
            self.x[dead] = self.rng.uniform(-1.0, 1.0, n)
            self.y[dead] = self.rng.uniform(-1.0, 1.0, n)

    def render(self, rgb: np.ndarray, state: SceneState) -> None:
        if state.stars <= 0.003:
            return

        h, w = rgb.shape[:2]
        scale = 0.055 + 0.10 * state.zoom
        projected_x = (0.5 + self.x * scale / self.depth) * w
        projected_y = (0.5 - self.y * scale / self.depth) * h
        columns = projected_x.astype(np.int32)
        rows = projected_y.astype(np.int32)
        valid = (
            (columns >= 0)
            & (columns < w)
            & (rows >= 0)
            & (rows < h)
        )
        if not valid.any():
            return

        rows = rows[valid]
        columns = columns[valid]
        depth = self.depth[valid]
        twinkle = 0.78 + 0.22 * np.sin(state.scene_time * self.frequency[valid] + self.phase[valid])
        alpha = (
            np.clip((1.0 - depth) / 0.82, 0.0, 1.0)
            * self.brightness[valid]
            * twinkle
            * state.stars
        )
        values = self.colors[valid] * alpha[:, None]
        np.add.at(rgb, (rows, columns), values)


@dataclass
class Streak:
    x: float
    y: float
    vx: float
    vy: float
    age: float
    life: float
    tail: float
    color: np.ndarray


class ShootingStars:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.streaks: list[Streak] = []
        self.next_spawn = 1.0e9
        self.last_time = 0.0

    def reset(self) -> None:
        self.streaks.clear()
        self.next_spawn = 1.0e9
        self.last_time = 0.0

    def update(self, dt: float, t: float) -> None:
        if t < self.last_time:
            self.reset()
        self.last_time = t

        if self.next_spawn > 1.0e8 and t > 8.5:
            self.next_spawn = t + 0.8
        if t > self.next_spawn:
            self.next_spawn = t + self.rng.uniform(2.4, 4.8)
            angle = math.radians(self.rng.uniform(18.0, 62.0))
            direction = self.rng.choice((-1.0, 1.0))
            speed = self.rng.uniform(0.55, 0.90)
            self.streaks.append(
                Streak(
                    x=self.rng.uniform(-0.55, 0.55),
                    y=self.rng.uniform(-0.40, -0.12),
                    vx=direction * math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,
                    age=0.0,
                    life=self.rng.uniform(0.9, 1.35),
                    tail=self.rng.uniform(0.12, 0.24),
                    color=np.array([0.72, 0.88, 1.0], dtype=np.float32),
                )
            )

        for streak in self.streaks:
            streak.age += dt
        self.streaks[:] = [s for s in self.streaks if s.age < s.life]

    def render(self, rgb: np.ndarray, state: SceneState) -> None:
        if state.stars <= 0.003:
            return
        h, w = rgb.shape[:2]
        for streak in self.streaks:
            fade = math.sin(math.pi * min(1.0, streak.age / streak.life)) ** 0.7
            if fade < 0.02:
                continue
            head_x = streak.x + streak.vx * streak.age
            head_y = streak.y + streak.vy * streak.age
            speed = math.hypot(streak.vx, streak.vy)
            dx = streak.vx / speed
            dy = streak.vy / speed
            steps = max(8, int(streak.tail * h))
            for k in range(steps):
                f = k / steps
                x = head_x - dx * streak.tail * f
                y = head_y - dy * streak.tail * f
                c = int((0.5 + x) * w)
                r = int((0.5 - y) * h)
                if 0 <= r < h and 0 <= c < w:
                    amount = (1.0 - f) ** 1.3 * fade * state.stars
                    rgb[r, c] = np.maximum(rgb[r, c], streak.color * amount)
