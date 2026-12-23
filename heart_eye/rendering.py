from pathlib import Path
from datetime import datetime

import numpy as np
import pygame

from .config import Config


class AsciiMapper:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.ramp = config.ramp
        self.color_levels = 24
        rng = np.random.default_rng(config.seed)
        self.dither = (
            rng.random((config.grid_rows, config.grid_columns)).astype(np.float32)
            - 0.5
        )

    def map(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scale = self.config.render_scale
        rows = self.config.grid_rows
        columns = self.config.grid_columns
        cells = rgb.reshape(rows, scale, columns, scale, 3).mean(axis=(1, 3))

        luminance = (
            0.30 * cells[..., 0]
            + 0.59 * cells[..., 1]
            + 0.11 * cells[..., 2]
        )
        normalized = np.clip((luminance - 0.13) / 0.87, 0.0, 1.0) ** 0.72
        indexes = np.clip(
            normalized * (len(self.ramp) - 1)
            + self.dither * 0.07 * (len(self.ramp) - 1),
            0,
            len(self.ramp) - 1,
        ).astype(np.int32)
        chars = np.asarray(list(self.ramp))[indexes]
        colors = np.clip(cells * (self.color_levels - 1), 0, self.color_levels - 1).astype(np.uint8)
        return chars, colors


class PygameDisplay:
    def __init__(self, config: Config) -> None:
        pygame.init()
        pygame.display.set_caption("Heart in an Eye")
        self.config = config
        self.screen = pygame.display.set_mode((config.width, config.height), pygame.RESIZABLE)
        self.help_visible = True
        self.fullscreen = False
        self.glyph_cache: dict[tuple[str, tuple[int, int, int]], pygame.Surface] = {}
        self.color_levels = 24

        path = pygame.font.match_font(config.font_name)
        cell_size = min(config.width / config.grid_columns, config.height / config.grid_rows)
        font_size = max(8, min(config.font_size, int(cell_size * 1.25)))
        self.font = pygame.font.Font(path, font_size)
        self.font.set_bold(True)
        self.info_font = pygame.font.Font(None, 22)

    def toggle_help(self) -> None:
        self.help_visible = not self.help_visible

    def toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        flags = pygame.FULLSCREEN if self.fullscreen else pygame.RESIZABLE
        self.screen = pygame.display.set_mode(
            (self.config.width, self.config.height),
            flags,
        )

    def screenshot(self) -> Path:
        directory = Path("screenshots")
        directory.mkdir(exist_ok=True)
        path = directory / f"heart-eye-{datetime.now():%Y%m%d-%H%M%S}.png"
        pygame.image.save(self.screen, path)
        return path

    def draw(self, chars: np.ndarray, colors: np.ndarray) -> None:
        self.screen.fill((1, 2, 5))
        width, height = self.screen.get_size()
        rows, columns = chars.shape
        cell_width = width / columns
        cell_height = height / rows

        for row in range(rows):
            for column in range(columns):
                char = str(chars[row, column])
                if char == " ":
                    continue
                quantized = tuple(int(value) for value in colors[row, column])
                color = tuple(
                    value * 255 // (self.color_levels - 1)
                    for value in quantized
                )
                key = (char, color)
                glyph = self.glyph_cache.get(key)
                if glyph is None:
                    glyph = self.font.render(char, False, color)
                    self.glyph_cache[key] = glyph
                x = int(column * cell_width + (cell_width - glyph.get_width()) / 2)
                y = int(row * cell_height + (cell_height - glyph.get_height()) / 2)
                self.screen.blit(glyph, (x, y))

        if self.help_visible:
            text = "R restart  |  SPACE pause  |  F fullscreen  |  S screenshot  |  H help  |  ESC quit"
            help_surface = self.info_font.render(text, True, (170, 190, 210))
            help_surface.set_alpha(210)
            self.screen.blit(help_surface, (12, 10))

    def close(self) -> None:
        pygame.quit()
