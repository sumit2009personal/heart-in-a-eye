from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    width: int = 1280
    height: int = 720
    grid_columns: int = 96
    grid_rows: int = 54
    render_scale: int = 2
    target_fps: int = 60
    seed: int = 1337
    duration: float = 22.0
    intro_duration: float = 1.35
    star_count: int = 1600
    ramp: str = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
    font_name: str = "consolas"
    font_size: int = 16
