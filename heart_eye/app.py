import pygame

from .config import Config
from .rendering import AsciiMapper, PygameDisplay
from .scenes import SceneRenderer
from .timeline import Timeline


class HeartEyeApp:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.display = PygameDisplay(config)
        self.renderer = SceneRenderer(config)
        self.mapper = AsciiMapper(config)
        self.timeline = Timeline(config.duration, config.intro_duration)
        self.clock = pygame.time.Clock()
        self.elapsed = 0.0
        self.paused = False
        self.running = True

    def _handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_ESCAPE, pygame.K_q):
                self.running = False
            elif event.key == pygame.K_r:
                self.elapsed = 0.0
                self.renderer.reset()
                self.timeline.reset()
            elif event.key == pygame.K_SPACE:
                self.paused = not self.paused
            elif event.key == pygame.K_h:
                self.display.toggle_help()
            elif event.key == pygame.K_f:
                self.display.toggle_fullscreen()
            elif event.key == pygame.K_s:
                self.display.screenshot()

    def _pointer(self) -> tuple[float, float]:
        width, height = self.display.screen.get_size()
        mouse_x, mouse_y = pygame.mouse.get_pos()
        return (
            (mouse_x / max(width, 1) * 2.0 - 1.0),
            (1.0 - mouse_y / max(height, 1) * 2.0),
        )

    def run(self) -> None:
        try:
            while self.running:
                for event in pygame.event.get():
                    self._handle_event(event)

                dt = min(self.clock.tick(self.config.target_fps) / 1000.0, 0.05)
                if self.paused:
                    dt = 0.0
                else:
                    self.elapsed += dt

                state = self.timeline.sample(self.elapsed, self._pointer(), dt)
                rgb = self.renderer.render(state, dt)
                chars, colors = self.mapper.map(rgb)
                self.display.draw(chars, colors)
                pygame.display.flip()
        finally:
            self.display.close()


def run(config: Config | None = None) -> None:
    HeartEyeApp(config or Config()).run()
