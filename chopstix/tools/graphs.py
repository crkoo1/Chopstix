"""Draw the training graphs of each version: success on the training checks, one SVG per stage.

    python -m chopstix.tools.graphs                          # redraw the graphs of every version
    python -m chopstix.tools.graphs best_version             # just one version
    python -m chopstix.tools.graphs --export runs/train      # first re-read the checks from the TensorBoard logs

Each version folder has results/runs.json (which runs belong to it) and logs/<run>.csv (one row per training check).
The graphs go to results/curves_<stage>.svg. Only --export needs the big run folders.

CSV columns: step, success (0 to 1), episodes (in that check), saved (1 if this check's policy was saved as the best
so far). train.py only saves a policy that beats the last saved one by --eval-min-delta, so the saved model (the last
row with saved = 1) isn't always the highest check.
"""

import argparse
import csv
import json
import math
from html import escape
from pathlib import Path

from chopstix.tools.common import ROOT

WINDOW = 5  # checks in the moving average
STAGES = {"hold": "Hold", "openclose": "Open and close", "pick": "Pick and place"}

WIDTH, PAD, GAP = 800, 20, 28  # whole image, outer padding, space between panels (px)
HEADER, PANEL_TOP, PANEL_BOTTOM = 76, 52, 44  # title + legend, then above and below each plot
AXIS_W = 42  # room for the % labels
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e6e6e6", "#b5b5b5", "#ffffff"
DOT, LINE, SAVED = "#84b9f3", "#257de0", "#0e3d7e"  # one blue, light to dark


def export_checks(run_dir: Path, out: Path) -> None:
    """Write one run's training checks from its TensorBoard log to a CSV."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log = EventAccumulator(str(run_dir / "tb"), size_guidance={"scalars": 0})
    log.Reload()
    success, episodes = log.Scalars("eval/success"), log.Scalars("eval/episodes")
    if [e.step for e in success] != [e.step for e in episodes]:
        raise ValueError(f"{run_dir}: the success and episode logs don't line up")
    min_delta = json.loads((run_dir / "config.json").read_text())["eval"]["min_delta"]
    out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    with out.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["step", "success", "episodes", "saved"])
        for s, n in zip(success, episodes):
            saved = best < 0 or s.value >= best + min_delta  # the same rule as train.py
            if saved:
                best = s.value
            w.writerow([s.step, f"{s.value:.6f}", int(n.value), int(saved)])


def read_checks(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        rows = [
            {"step": int(r["step"]), "success": float(r["success"]), "episodes": int(r["episodes"]), "saved": r["saved"] == "1"}
            for r in csv.DictReader(f)
        ]
    if not rows:
        raise ValueError(f"{path} has no checks")
    return rows


def step_ticks(largest: int, max_intervals: int) -> list[float]:
    """Evenly spaced round numbers from 0 to just past the largest step."""
    power = 10 ** math.floor(math.log10(largest / max_intervals))
    size = next(m * power for m in (1, 2, 5, 10) if math.ceil(largest / (m * power)) <= max_intervals)
    return [i * size for i in range(math.ceil(largest / size) + 1)]


def step_label(value: float, largest: float) -> str:
    if value == 0:
        return "0"
    return f"{value / 1e6:g}M" if largest >= 1e6 else f"{value / 1e3:g}K"


def text(x: float, y: float, s: str, size: int = 12, fill: str = MUTED, anchor: str = "start", extra: str = "") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" {extra}>{escape(s)}</text>'


def draw_panel(name: str, rows: list[dict], gate: float, x0: float, y0: float, w: float, h: float, intervals: int) -> list[str]:
    """One run. (x0, y0) is the panel's top-left corner; w is the panel's width and h is the plot's height."""
    left, right, top, bottom = x0 + AXIS_W, x0 + w - 14, y0 + PANEL_TOP, y0 + PANEL_TOP + h
    ticks = step_ticks(rows[-1]["step"], intervals)

    def px(step: float) -> float:
        return left + (right - left) * step / ticks[-1]

    def py(success: float) -> float:
        return bottom - (bottom - top) * success

    sizes = sorted({r["episodes"] for r in rows})
    size = str(sizes[0]) if len(sizes) == 1 else f"{sizes[0]} to {sizes[-1]}"
    out = [
        f'<text x="{x0:.1f}" y="{y0 + 16:.1f}" font-size="13" fill="{INK}"><tspan font-weight="600">{escape(name)}</tspan>'
        f'<tspan dx="8" font-size="12" fill="{MUTED}">{len(rows)} checks, {size} episodes each</tspan></text>'
    ]
    for v in (0, 0.25, 0.5, 0.75, 1):
        colour = AXIS if v == 0 else GRID
        out.append(f'<line x1="{left:.1f}" x2="{right:.1f}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="{colour}"/>')
        out.append(text(left - 8, py(v) + 4, f"{v:.0%}", anchor="end"))
    for t in ticks:
        out.append(text(px(t), bottom + 18, step_label(t, ticks[-1]), anchor="middle"))
    out.append(text((left + right) / 2, bottom + 37, "Training steps", anchor="middle"))
    if gate:
        out.append(
            f'<line x1="{left:.1f}" x2="{right:.1f}" y1="{py(gate):.1f}" y2="{py(gate):.1f}" stroke="{MUTED}" stroke-dasharray="5 4"/>'
        )

    radius = 4 if len(rows) <= 12 else 2.2
    out += [f'<circle cx="{px(r["step"]):.1f}" cy="{py(r["success"]):.1f}" r="{radius}" fill="{DOT}"/>' for r in rows]
    if len(rows) > WINDOW:
        points = []
        for i in range(WINDOW - 1, len(rows)):
            mean = sum(r["success"] for r in rows[i - WINDOW + 1 : i + 1]) / WINDOW
            points.append(f"{px(rows[i]['step']):.1f},{py(mean):.1f}")
        out.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{LINE}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )

    saved = [r for r in rows if r["saved"]][-1]
    sx, sy = px(saved["step"]), py(saved["success"])
    out.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="5" fill="{SAVED}" stroke="{SURFACE}" stroke-width="2"/>')
    halo = f'font-weight="600" stroke="{SURFACE}" stroke-width="4" stroke-linejoin="round" paint-order="stroke"'
    label_x = min(max(sx, left + 26), right - 20)  # stay clear of the % labels and the right edge
    label_y = sy + 22 if gate and 9 < sy - py(gate) < 27 else sy - 12  # go below the dot if the gate line is in the way
    out.append(text(label_x, label_y, f"{saved['success']:.0%}", 13, INK, "middle", halo))
    return out


def draw_legend(gate: float, has_line: bool) -> list[str]:
    x, y = PAD, 62
    out = [f'<circle cx="{x + 5}" cy="{y - 4}" r="4" fill="{DOT}"/>', text(x + 16, y, "One check")]
    x += 100
    if has_line:
        out.append(f'<line x1="{x}" x2="{x + 22}" y1="{y - 4}" y2="{y - 4}" stroke="{LINE}" stroke-width="2" stroke-linecap="round"/>')
        out.append(text(x + 30, y, f"Average of the last {WINDOW} checks"))
        x += 206
    out += [f'<circle cx="{x + 5}" cy="{y - 4}" r="5" fill="{SAVED}"/>', text(x + 16, y, "Check the saved model came from")]
    x += 226
    if gate:
        out.append(f'<line x1="{x}" x2="{x + 22}" y1="{y - 4}" y2="{y - 4}" stroke="{MUTED}" stroke-dasharray="5 4"/>')
        out.append(text(x + 30, y, f"{gate:.0%} gate to pass the stage"))
    return out


def draw_stage(stage: str, runs: dict[str, list[dict]], gate: float) -> str:
    """The SVG of one stage, with one panel per run (two per row)."""
    columns = min(len(runs), 2)
    w = (WIDTH - 2 * PAD - GAP * (columns - 1)) / columns
    h, intervals = (220, 8) if columns == 1 else (160, 5)
    panel_h = PANEL_TOP + h + PANEL_BOTTOM
    grid_rows = math.ceil(len(runs) / columns)
    height = HEADER + grid_rows * panel_h + (grid_rows - 1) * GAP + PAD / 2

    title = f"{STAGES[stage]}: success on training checks"
    body = [text(PAD, 34, title, 17, INK, extra='font-weight="600"')]
    if columns > 1:
        body.append(text(WIDTH - PAD, 34, "Each run has its own step scale", anchor="end"))
    body += draw_legend(gate, any(len(r) > WINDOW for r in runs.values()))
    for i, (name, rows) in enumerate(runs.items()):
        x0 = PAD + (i % columns) * (w + GAP)
        y0 = HEADER + (i // columns) * (panel_h + GAP) + 6
        body += draw_panel(name, rows, gate, x0, y0, w, h, intervals)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:.0f}" width="{WIDTH}" height="{height:.0f}" '
        f'role="img" font-family="{FONT}">\n<title>{escape(title)} ({escape(", ".join(runs))})</title>\n'
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1:.0f}" rx="8" fill="{SURFACE}" stroke="{GRID}"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def draw_version(version: Path, export: Path | None = None) -> None:
    runs = json.loads((version / "results" / "runs.json").read_text(encoding="utf-8"))
    recipe = json.loads((version / "recipe.json").read_text(encoding="utf-8"))
    gates = {s["name"]: s.get("gate", 0) for s in recipe["stages"]}
    if export:
        for name in runs:
            export_checks(export / name, version / "logs" / f"{name}.csv")
    for stage in STAGES:
        checks = {name: read_checks(version / "logs" / f"{name}.csv") for name, r in runs.items() if r["stage"] == stage}
        if checks:
            out = version / "results" / f"curves_{stage}.svg"
            out.write_text(draw_stage(stage, checks, gates.get(stage, 0)), encoding="utf-8", newline="\n")
            print(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("versions", nargs="*", type=Path, help="version folders (default: all of them)")
    p.add_argument("--export", type=Path, metavar="RUNS", help="folder with the run folders, e.g. runs/train")
    args = p.parse_args(argv)
    versions = args.versions or [ROOT / "best_version", *sorted(f.parent for f in (ROOT / "other_versions").glob("*/recipe.json"))]
    for version in versions:
        draw_version(version, args.export)


if __name__ == "__main__":
    main()
