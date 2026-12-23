import math

import numpy as np

from .config import Config
from .effects import ShootingStars, StarField
from .timeline import SceneState, ease


def smoothstep(a: float, b: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a: np.ndarray, b: np.ndarray, k: np.ndarray) -> np.ndarray:
    if a.ndim == 1 and k.ndim >= 2:
        k = k[..., None]
    elif k.ndim == a.ndim - 1:
        k = k[..., None]
    return a * (1.0 - k) + b * k


def noise1d(rng: np.random.Generator, n: int, grid: int) -> np.ndarray:
    base = rng.random(grid).astype(np.float32)
    indexes = np.arange(n, dtype=np.float32) * grid / n
    i0 = indexes.astype(np.int64) % grid
    i1 = (i0 + 1) % grid
    fraction = indexes - np.floor(indexes)
    return base[i0] * (1.0 - fraction) + base[i1] * fraction


def normalize(values: np.ndarray, strength: float = 3.0) -> np.ndarray:
    return np.clip(
        0.5 + (values - values.mean()) / (values.std() * strength + 1e-9),
        0.0,
        1.0,
    ).astype(np.float32)


def lid_edges(u: np.ndarray, openness: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = np.clip(u / 0.78, -1.3, 1.3)
    width = np.where(s < -0.12, 0.88, 1.12)
    upper_curve = np.clip(1.0 - ((s + 0.12) / width) ** 2, 0.0, 1.0) ** 0.8
    lower_curve = np.clip(1.0 - (s - 0.08) ** 2, 0.0, 1.0) ** 0.9
    crease = 0.03 * lower_curve
    lower = crease + (0.20 * lower_curve - crease) * (0.35 + 0.65 * openness)
    upper = lower + (-0.30 * upper_curve - lower) * openness
    return upper, lower, upper_curve, lower_curve


class SceneRenderer:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.height = config.grid_rows * config.render_scale
        self.width = config.grid_columns * config.render_scale
        xs = (np.arange(self.width, dtype=np.float32) + 0.5) / self.width - 0.5
        ys = (np.arange(self.height, dtype=np.float32) + 0.5) / self.height - 0.5
        self.X = np.broadcast_to(xs[None, :], (self.height, self.width)).copy()
        self.Y = np.broadcast_to(ys[:, None], (self.height, self.width)).copy()
        self.R = np.sqrt(self.X * self.X + self.Y * self.Y)

        rng = np.random.default_rng(config.seed)
        self.skin_noise = rng.random((96, 96), dtype=np.float32)
        self.wrinkle_noise = rng.random((96, 96), dtype=np.float32)
        self.vein_noise = rng.random((96, 96), dtype=np.float32)
        self.iris_noise = rng.random((128, 128), dtype=np.float32)
        self.nebula_noise = rng.random((96, 96), dtype=np.float32)
        self.iris_fiber1 = normalize(
            0.5 * noise1d(rng, 4096, 900)
            + 0.3 * noise1d(rng, 4096, 300)
            + 0.2 * noise1d(rng, 4096, 120)
        )
        self.iris_fiber2 = normalize(
            0.5 * noise1d(rng, 4096, 700)
            + 0.3 * noise1d(rng, 4096, 200)
            + 0.2 * noise1d(rng, 4096, 80)
        )
        self.iris_fiber3 = normalize(noise1d(rng, 4096, 13))
        self.iris_fiber4 = normalize(noise1d(rng, 4096, 48))
        self.intro_x = rng.uniform(-36.0, 36.0, (self.height, self.width)).astype(np.float32)
        self.intro_y = rng.uniform(-36.0, 36.0, (self.height, self.width)).astype(np.float32)
        self.intro_particles = (rng.random((self.height, self.width)) < 0.12).astype(np.float32)
        self.star_field = StarField(config.star_count, config.seed)
        self.shooting_stars = ShootingStars(config.seed + 11)

    def reset(self) -> None:
        self.star_field.reset()
        self.shooting_stars.reset()

    def render(self, state: SceneState, dt: float) -> np.ndarray:
        self.star_field.update(dt, state.zoom)
        self.shooting_stars.update(dt, state.scene_time)

        space = self._render_space(state)
        eye, pupil = self._render_eye(state, space)
        eye = self._apply_intro(eye, state.intro)
        blend = np.maximum(pupil * state.portal, state.space_fill)
        rgb = eye * (1.0 - blend[..., None]) + space * blend[..., None]

        rgb = self._bloom(rgb)
        rgb = 1.0 - np.exp(-2.0 * np.clip(rgb, 0.0, None))
        vignette = 1.0 - 0.30 * smoothstep(0.4, 1.0, self.R)
        rgb *= vignette[..., None] * ease(state.scene_time / 1.2)
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)

    def _apply_intro(self, eye: np.ndarray, intro: float) -> np.ndarray:
        if intro >= 1.0:
            return eye

        scatter = 1.0 - intro
        columns = np.arange(self.width, dtype=np.float32)[None, :]
        rows = np.arange(self.height, dtype=np.float32)[:, None]
        source_x = np.clip(
            columns + self.intro_x * scatter,
            0.0,
            self.width - 1.0,
        ).astype(np.int32)
        source_y = np.clip(
            rows + self.intro_y * scatter,
            0.0,
            self.height - 1.0,
        ).astype(np.int32)
        particles = eye[source_y, source_x]
        particle_strength = scatter ** 1.5 * self.intro_particles[..., None]
        return eye * intro + particles * particle_strength

    def _bloom(self, rgb: np.ndarray) -> np.ndarray:
        bright = np.clip(rgb - 0.45, 0.0, None)
        output = rgb
        for factor, weight in ((2, 0.40), (4, 0.30)):
            if self.height % factor != 0 or self.width % factor != 0:
                continue
            sampled = bright.reshape(
                self.height // factor,
                factor,
                self.width // factor,
                factor,
                3,
            ).mean(axis=(1, 3))
            for _ in range(2):
                sampled = (
                    sampled * 2.0
                    + np.roll(sampled, 1, axis=0)
                    + np.roll(sampled, -1, axis=0)
                    + np.roll(sampled, 1, axis=1)
                    + np.roll(sampled, -1, axis=1)
                ) / 6.0
            output = output + weight * np.repeat(
                np.repeat(sampled, factor, axis=0),
                factor,
                axis=1,
            )
        return output

    def _sample(self, texture: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        h, w = texture.shape
        x = np.mod(u, 1.0) * w
        y = np.mod(v, 1.0) * h
        x0 = np.floor(x).astype(np.int32)
        y0 = np.floor(y).astype(np.int32)
        x1 = (x0 + 1) % w
        y1 = (y0 + 1) % h
        fx = x - x0
        fy = y - y0
        a = texture[y0, x0] * (1.0 - fx) + texture[y0, x1] * fx
        b = texture[y1, x0] * (1.0 - fx) + texture[y1, x1] * fx
        return a * (1.0 - fy) + b * fy

    def _render_eye(self, state: SceneState, space: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = math.exp(math.log(14.0) * state.zoom)
        iz = 1.0 / z
        px = iz / self.height
        u = self.X * iz
        v = self.Y * iz
        pm_u = u - state.gaze_x
        pm_v = v - state.gaze_y
        r = np.sqrt(pm_u * pm_u + pm_v * pm_v)
        near = z < 3.4

        pupil_radius = 0.098 * (
            0.76
            + 0.24 * ease((state.scene_time - 1.8) / 3.5)
        ) * (
            1.0 + 0.025 * math.sin(1.9 * state.scene_time)
        ) * (
            1.0 + 0.30 * state.zoom
        )
        iris_radius = 0.27
        rps = pupil_radius * z

        if near:
            s = u / 0.78
            sa = np.clip(s, -1.3, 1.3)
            vu, vl, _, _ = lid_edges(u, state.eye_open)
            vt = v + 0.055 * sa
            du_in = vt - vu
            dl_in = vl - vt
            d_in = np.minimum(du_in, dl_in)
            m_in = np.clip(d_in / (1.6 * px) + 0.5, 0.0, 1.0)

        angle = (np.arctan2(pm_v, pm_u) / (2.0 * math.pi)) % 1.0
        ia = (angle * 4096).astype(np.int32) % 4096
        rn = np.clip((r - pupil_radius) / (iris_radius - pupil_radius), 0.0, 1.3)
        rb = rn * 14.0
        i0 = np.floor(rb).astype(np.int32)
        fraction = rb - i0
        fiber = (
            0.55 * self.iris_fiber1[ia]
            + 0.45 * (
                self.iris_fiber2[(ia + i0 * 131) % 4096] * (1.0 - fraction)
                + self.iris_fiber2[(ia + (i0 + 1) * 131) % 4096] * fraction
            )
        )
        zig = np.abs((angle * 34.0) % 1.0 - 0.5) * 2.0 - 0.5
        color_ridge = 0.34 + 0.20 * (self.iris_fiber3[ia] - 0.5) + 0.035 * zig
        iris_mix = smoothstep(-0.10, 0.22, rn - color_ridge)
        amber = np.array([0.80, 0.45, 0.10], dtype=np.float32)
        rust = np.array([0.42, 0.20, 0.06], dtype=np.float32)
        iris = mix(amber, rust, iris_mix)
        iris *= (0.45 + 1.05 * fiber)[..., None]
        iris += np.array([0.22, 0.11, 0.0], dtype=np.float32) * (
            np.exp(-((rn - color_ridge) / 0.07) ** 2) * (0.2 + fiber)
        )[..., None]
        cry = (self.iris_fiber4[ia] > 0.72) * smoothstep(0.65, 0.18, rn)
        iris *= (1.0 - 0.55 * cry)[..., None]
        iris *= (1.0 - 0.82 * smoothstep(0.62, 1.0, rn))[..., None]
        iris *= (0.55 + 0.45 * smoothstep(0.0, 0.07, rn))[..., None]
        if near:
            iris *= (0.30 + 0.70 * smoothstep(0.0, 0.16, du_in))[..., None]

        if near:
            s = u / 0.78
            cw = smoothstep(0.40, 0.95, np.abs(s))
            sclera_shade = (
                (0.38 + 0.62 * smoothstep(0.0, 0.22, du_in))
                * (0.72 + 0.28 * smoothstep(0.0, 0.10, dl_in))
                * (1.0 - 0.30 * cw)
            )
            sclera = np.array([0.80, 0.82, 0.86], dtype=np.float32) * sclera_shade[..., None]
            sclera = mix(
                sclera,
                np.array([0.86, 0.50, 0.46], dtype=np.float32) * sclera_shade[..., None],
                cw * 0.35,
            )
            vein = np.clip(
                (
                    self._sample(self.vein_noise, u * 85.0 + 40.0, v * 85.0 + 70.0)
                    - 0.925
                ) * 14.0,
                0.0,
                1.0,
            )
            vein *= (0.25 + 0.75 * cw) * smoothstep(0.12, 0.32, np.abs(pm_u))
            sclera = mix(
                sclera,
                np.array([0.62, 0.15, 0.14], dtype=np.float32),
                vein * 0.65,
            )
            iris_boundary = np.clip((iris_radius - r) / (1.6 * px) + 0.5, 0.0, 1.0)
            inside = mix(sclera, iris, iris_boundary)
        else:
            inside = iris

        vignette = 0.25 + 0.75 * smoothstep(0.0, 0.30 * rps, rps - self.R)
        pupil = np.clip((pupil_radius - r) / (1.6 * px) + 0.5, 0.0, 1.0)
        inside = mix(inside, space * vignette[..., None], pupil)

        fade = max(0.0, min(1.0, 1.0 - (z - 1.6) / 2.4))
        if fade > 0.0:
            dd = np.sqrt((pm_u - 0.075) ** 2 + (pm_v + 0.040) ** 2)
            win = np.clip(1.0 - (dd - 0.030) / (1.4 * px + 0.004), 0.0, 1.0)
            dd2 = np.sqrt((pm_u + 0.045) ** 2 + (pm_v - 0.050) ** 2)
            win2 = np.clip(1.0 - (dd2 - 0.009) / (1.4 * px + 0.003), 0.0, 1.0) * 0.5
            inside += (win + win2)[..., None] * fade * np.array(
                [1.0, 0.98, 0.95],
                dtype=np.float32,
            ) * 1.4

        if not near:
            return np.clip(inside, 0.0, 1.0), pupil

        if z < 2.6:
            vu, vl, _, _ = lid_edges(u, state.eye_open)
            mid = 0.5 * (vu + vl)
            upper = vt < mid
            du = np.maximum(vu - vt, 0.0)
            dl = np.maximum(vt - vl, 0.0)
            dd = np.where(upper, du, dl)
            texture = self._sample(self.skin_noise, u * 120.0 + 100.0, v * 120.0 + 100.0)
            base = np.array([0.62, 0.40, 0.29], dtype=np.float32)
            skin = base * (0.90 + 0.20 * texture)[..., None]
            shade = 0.50 + 0.50 * smoothstep(0.0, 0.30, dd)
            shade *= 1.0 + 0.10 * np.exp(-((v + 0.20) / 0.09) ** 2)
            shade *= 1.0 - 0.42 * np.exp(-((du - 0.075) / 0.020) ** 2) * upper
            shade *= 1.0 + 0.08 * np.exp(-((dl - 0.09) / 0.04) ** 2) * (~upper)
            skin *= shade[..., None]

            lid_zone = smoothstep(0.075, 0.03, du) * upper
            skin = mix(
                skin,
                np.array([0.68, 0.40, 0.31], dtype=np.float32) * shade[..., None],
                lid_zone * 0.5,
            )

            side_balance = np.clip(1.0 - np.abs(s), 0.0, 1.0)
            eyebrow = np.exp(
                -((vt + 0.42 + 0.10 * s * s) / (0.040 + 0.012 * side_balance)) ** 2
            )
            hair = 0.55 + 0.9 * self._sample(self.wrinkle_noise, u * 90.0, v * 30.0)
            skin = mix(
                skin,
                np.array([0.10, 0.06, 0.04], dtype=np.float32),
                np.clip(eyebrow * hair, 0.0, 0.92),
            )

            lid_line = np.exp(-(du / 0.010) ** 2) * upper
            skin = mix(
                skin,
                np.array([0.05, 0.03, 0.022], dtype=np.float32),
                np.clip(lid_line * (1.0 - 0.3 * state.eye_open) * 0.9, 0.0, 1.0),
            )
            lower_lid = smoothstep(0.014, 0.0, dl) * (~upper)
            skin = mix(
                skin,
                np.array([0.74, 0.34, 0.30], dtype=np.float32),
                lower_lid * 0.7,
            )
            lower_glow = np.exp(-((dl - 0.016) / 0.006) ** 2) * (~upper)
            lower_glow *= 0.35 + 0.65 * self._sample(
                self.wrinkle_noise,
                u * 60.0,
                v * 60.0,
            )
            skin += (
                lower_glow * 0.55
            )[..., None] * np.array([1.0, 0.85, 0.75], dtype=np.float32)
            pore = (
                self._sample(self.wrinkle_noise, u * 150.0 + 7.0, v * 150.0 + 3.0) > 0.985
            ) * 0.35 * (0.4 + texture) * smoothstep(0.0, 0.30, dd)
            skin += pore[..., None] * np.array([1.0, 0.9, 0.8], dtype=np.float32)
            color = mix(skin, inside, m_in)

            canthus = np.exp(
                -(((u + 0.78 * 0.90) / 0.045) ** 2 + ((vt - 0.025) / 0.032) ** 2)
            ) * smoothstep(0.1, 0.5, state.eye_open)
            color = mix(
                color,
                np.array([0.82, 0.42, 0.38], dtype=np.float32),
                canthus * 0.85,
            )

            lash_texture = 0.72 + 0.28 * np.sin(u * 240.0 + v * 30.0)
            upper_lash = np.exp(-((v - (vu - 0.010)) / 0.0045) ** 2)
            upper_lash *= smoothstep(0.37, 0.10, np.abs(u)) * lash_texture
            lower_lash = np.exp(-((v - (vl + 0.010)) / 0.006) ** 2)
            lower_lash *= smoothstep(0.30, 0.10, np.abs(u))
            color = mix(
                color,
                np.array([0.035, 0.012, 0.008], dtype=np.float32),
                np.clip(upper_lash * 0.78 + lower_lash * 0.45, 0.0, 1.0),
            )
            return np.clip(color, 0.0, 1.0), pupil

        return np.clip(inside, 0.0, 1.0), pupil

    def _render_space(self, state: SceneState) -> np.ndarray:
        rgb = np.empty((self.height, self.width, 3), dtype=np.float32)
        rgb[:] = (0.002, 0.004, 0.012)

        heart_scale = state.heart_scale
        hx = self.X / heart_scale
        hy = -self.Y / heart_scale
        heart_equation = (hx * hx + hy * hy - 1.0) ** 3 - hx * hx * hy ** 3
        circle_equation = self.R / 0.30 - 1.0
        q = circle_equation * (1.0 - state.heart) + heart_equation * state.heart

        noise = self._sample(
            self.nebula_noise,
            hx * 5.0 + 0.5 + state.scene_time * 0.012,
            hy * 5.0 + 0.5,
        )
        inside = np.clip(-q / 0.18, 0.0, 1.0)
        body = np.where(
            q < 0.0,
            0.52 + 0.48 * np.sqrt(inside),
            np.exp(-np.clip(q, 0.0, 10.0) * 3.2) * 0.55,
        )
        body *= 0.65 + 0.65 * noise

        deep = np.array([0.72, 0.035, 0.20], dtype=np.float32)
        light = np.array([1.0, 0.32, 0.58], dtype=np.float32)
        nebula = deep + (light - deep) * inside[..., None]
        nebula *= body[..., None]
        nebula *= state.nebula
        rgb += nebula

        halo = np.exp(-np.clip(q, 0.0, 10.0) * 2.3) * (0.5 + noise) * 0.18
        rgb += halo[..., None] * np.array([0.78, 0.08, 0.28], dtype=np.float32)

        self.star_field.render(rgb, state)
        self.shooting_stars.render(rgb, state)
        return np.clip(rgb, 0.0, 1.0)
