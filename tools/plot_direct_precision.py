#!/usr/bin/env python3
"""Plot viewport positioning coverage or certified direct escape-count bounds."""

from __future__ import annotations

import argparse
import csv
import math
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_grid(path: Path, statistic: str | None):
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("the CSV contains no precision results")

    position = "within_tolerance_fraction" in rows[0]
    if position and statistic is not None:
        raise ValueError("--statistic selects an escape-count statistic; omit it for viewport resolution")
    view_keys = ("center_x", "center_y", "zoom", "width", "height",
                 "tolerance_pixels" if position else "max_iterations")
    view = {key: rows[0][key] for key in view_keys}
    if any(any(row[key] != view[key] for key in view_keys) for row in rows):
        raise ValueError("the CSV must describe one viewport with the same measurement settings")

    values = {}
    for row in rows:
        pair = (int(row["mantissa_bits"]), int(row["exponent_bits"]))
        if pair in values:
            raise ValueError(f"duplicate format {pair}")
        if position:
            pixels = int(view["width"]) * int(view["height"])
            hits = int(row["within_tolerance_pixels"])
            share = Fraction(row["within_tolerance_fraction"])
            if not 0 <= hits <= pixels or pixels <= 0 or share != Fraction(hits, pixels):
                raise ValueError(f"invalid coverage for format {pair}")
            values[pair] = (float(100 * share),)
        else:
            name = statistic or "mean"
            lower = Fraction(row[f"{name}_lo"])
            upper = Fraction(row[f"{name}_hi"])
            if not 0 <= lower <= upper <= int(view["max_iterations"]):
                raise ValueError(f"invalid bounds for format {pair}")
            values[pair] = (float(lower), float(upper))

    mantissas = sorted({pair[0] for pair in values})
    exponents = sorted({pair[1] for pair in values})
    if len(values) != len(mantissas) * len(exponents):
        raise ValueError("the CSV is missing precision pairs from the rectangular sweep")
    m, e = np.meshgrid(mantissas, exponents)
    bounds = np.array([[values[p, q] for p in mantissas] for q in exponents])
    return view, m, e, bounds


def draw(path: Path, output: Path, statistic: str | None) -> None:
    view, mantissas, exponents, bounds = read_grid(path, statistic)
    if "tolerance_pixels" in view:
        z = bounds[:, :, 0]
        figure = plt.figure(figsize=(8, 5), layout="constrained")
        label = "Pixels within tolerance (%)"
        if min(z.shape) > 1:
            ax = figure.add_subplot(projection="3d")
            ax.plot_surface(mantissas, exponents, z, cmap="viridis", vmin=0, vmax=100)
            ax.set(xlabel="Mantissa bits", ylabel="Exponent bits", zlabel=label, zlim=(0, 100))
        else:
            ax = figure.add_subplot()
            fixed_exponent = z.shape[0] == 1
            x = mantissas if fixed_exponent else exponents
            ax.plot(x.ravel(), z.ravel(), marker="o")
            ax.set(xlabel="Mantissa bits" if fixed_exponent else "Exponent bits",
                   ylabel=label, ylim=(-2, 102))
            fixed = (f"{exponents.flat[0]} exponent bits" if fixed_exponent
                     else f"{mantissas.flat[0]} mantissa bits")
            ax.set_title(fixed)
        figure.suptitle(f"Pixel positions within {view['tolerance_pixels']} pixel on each axis"
                        f" · {view['width']} × {view['height']}")
        figure.savefig(output, dpi=170)
        plt.close(figure)
        return
    figure, axes = plt.subplots(
        1, 2, figsize=(12, 5), subplot_kw={"projection": "3d"}, layout="constrained"
    )
    height = max(float(bounds.max()), 1.0)
    scale_power = math.floor(math.log10(height)) if height >= 10000 else 0
    scale = 10.0**scale_power
    units = "Iterations per pixel"
    if scale_power:
        units += rf" ($\times 10^{{{scale_power}}}$)"
    for index, (ax, label) in enumerate(zip(axes, ("Lower bound", "Upper bound"))):
        z = bounds[:, :, index] / scale
        if min(z.shape) > 1:
            ax.plot_surface(mantissas, exponents, z, cmap="viridis", vmin=0, vmax=height / scale)
        else:
            ax.plot(mantissas.ravel(), exponents.ravel(), z.ravel(), marker="o")
        ax.set_title(label)
        ax.set_xlabel("Mantissa bits")
        ax.set_ylabel("Exponent bits")
        ax.set_zlabel(units)
        ax.set_zlim(0, height / scale)
        ax.view_init(elev=27, azim=-127)

    figure.suptitle(
        f"Certified {statistic or 'mean'} escape-count error · {view['width']} × {view['height']}"
        f" · cap {int(view['max_iterations']):,}"
    )
    figure.savefig(output, dpi=170)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--statistic", choices=("mean", "median"), help="escape-count CSV only (default: mean)")
    args = parser.parse_args()
    draw(args.csv, args.output, args.statistic)


if __name__ == "__main__":
    main()
