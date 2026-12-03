"""Write an SVG preview of true HumanoidBench target workspace (no matplotlib)."""

import html
from pathlib import Path

import numpy as np

from curriculum import DistanceTargetSampler


def main():
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    configs = [
        ("Original distribution", "original", 0),
        ("Adaptive: easy", "adaptive", 0),
        ("Adaptive: full range", "adaptive", 2),
    ]
    W, H = 1050, 380
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#22313d}</style>",
    ]
    for j, (label, mode, level) in enumerate(configs):
        x0 = 20 + j * 350
        y0 = 70
        rect_w, rect_h = 304, 260
        lines.extend(
            [
                f'<text x="{x0 + 152}" y="33" text-anchor="middle" font-weight="bold" font-size="17">{html.escape(label)}</text>',
                f'<text x="{x0 + 152}" y="53" text-anchor="middle" font-size="11">500 sampled goals; top-down x/y</text>',
                f'<rect x="{x0}" y="{y0}" width="{rect_w}" height="{rect_h}" fill="white" stroke="#708090"/>',
            ]
        )
        sample = DistanceTargetSampler(mode, seed=19)
        for _ in range(500):
            g = sample.sample(np.array([0.7, 0.0, 1.0]), level=level)
            x = x0 + (g[0] - 0.7) / 0.3 * rect_w
            y = y0 + (0.5 - g[1]) / 0.999999 * rect_h
            lines.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.2" fill="#3979bd" opacity=".30"/>'
            )
        lines.append(
            f'<circle cx="{x0}" cy="{y0 + rect_h / 2}" r="6" fill="#dd6b3d" stroke="white" stroke-width="2"/>'
        )
        lines.append(
            f'<text x="{x0 + 2}" y="{y0 + rect_h + 23}" font-size="11">x: 0.7 → 1.0 m; box = orange</text>'
        )
    lines.append("</svg>")
    target = out / "target_sampling.svg"
    target.write_text("\n".join(lines))
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
