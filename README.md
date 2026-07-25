# race-master

A real-time driving-coach overlay for **Le Mans Ultimate**.

Existing overlays show you a delta. This one tells you *why*:

```
-0.64s  โค้ง 3: เบรกเร็วไป 15 ม. — เลื่อนจุดเบรกให้ช้าลง
-0.64s  โค้ง 3: ลงคันเร่งช้าไป 15 ม. — เปิดคันเร่งเร็วขึ้นหลังพ้น apex
-0.64s  โค้ง 3: ปล่อยไหล 0.69 วิ — ต่อเบรกกับคันเร่งให้ชิดกัน
```

## Try it without the game

The analysis pipeline runs anywhere — macOS, Linux, no sim required — against a
generated lap:

```bash
uv sync --extra overlay
uv run race-master demo              # the overlay
uv run race-master --headless demo   # the same coaching, as text
```

## Status

The analysis core is complete and tested. Live telemetry is **not finished**: the
shared-memory reader needs its struct layout verified against a running copy of LMU,
and `lap_distance` still has to be read from the scoring buffer.

See [docs/windows-spike.md](docs/windows-spike.md) — that is the next task, and it
should come before any more analysis work.

## Commands

```bash
uv run race-master demo                        # generated lap, no game needed
uv run race-master replay sessions/spa.npz     # a recorded session
uv run race-master record sessions/spa.npz     # capture live (Windows)
uv run race-master live                        # coach live (Windows)
uv run race-master probe                       # verify the shared-memory layout

uv run pytest
uv run ruff check . && uv run ruff format .
uv run pyright
```

`--headless` prints coaching instead of drawing it. `--fast` replays without pacing
to wall clock.

## Requirements

Windows, with LMU running in **borderless windowed** mode — the transparent overlay
does not composite over exclusive fullscreen. Needs the community rF2 Shared Memory
Map Plugin installed in the game's `Plugins/` directory.

Development and tests run on any platform.
