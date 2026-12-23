# Heart in an Eye

A procedural eye-to-space animation that renders every frame as colored ASCII art.

This project is inspired by the original eye animation but uses a modular
architecture, Pygame rendering, mouse-reactive gaze, a smoother portal
transition, shooting stars, and a configurable timeline.

## Run

```powershell
git clone https://github.com/sumit2009personal/heart-in-a-eye.git
cd heart-in-a-eye
python -m pip install -r requirements.txt
python main.py
```

## Controls

| Key | Action |
| --- | --- |
| `R` | Restart the animation |
| `Space` | Pause/resume |
| `F` | Toggle fullscreen |
| `S` | Save a screenshot to `screenshots/` |
| `H` | Toggle the help overlay |
| `Esc` or `Q` | Quit |

Move the mouse during the first part of the animation to make the eye follow
the pointer.

## Architecture

- `heart_eye/timeline.py` - named animation phases and smooth transitions
- `heart_eye/scenes.py` - procedural eye, pupil portal, and heart nebula
- `heart_eye/effects.py` - star depth, twinkle, and shooting-star effects
- `heart_eye/rendering.py` - RGB-to-ASCII mapping and Pygame glyph display
- `heart_eye/app.py` - event loop, timing, controls, and restart behavior
- `heart_eye/config.py` - resolution, seed, timeline, and visual settings

The renderer produces a NumPy RGB array, downscales it into ASCII cells,
maps brightness to a character ramp, quantizes color, and draws cached glyph
surfaces with Pygame.

## Customize

Edit `heart_eye/config.py` to change:

- Window size
- ASCII grid resolution
- Target FPS
- Random seed
- Star count
- Animation duration
- Character ramp

The timeline can be tuned in `heart_eye/timeline.py`. The eye and nebula
formulas live in `heart_eye/scenes.py`.

## Tests

```powershell
python -m unittest discover -s tests -v
```
