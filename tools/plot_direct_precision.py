#!/usr/bin/env python3
"""Plot viewport resolution, perturbation precision sweeps, or direct escape-count bounds."""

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


def draw_perturb(rows: list[dict[str, str]], output: Path) -> None:
    """Plot measured widths only. A missing sample comparison is a gap."""
    view = rows[0]
    settings = ("center_x", "center_y", "zoom", "width", "height", "max_iterations",
                "tolerance_pixels", "periodicity", "rebase", "max_tiles", "certificate_steps",
                "sample_count")
    pixels = int(view["width"]) * int(view["height"])
    samples = int(view["sample_count"])
    groups = {}
    for row in rows:
        if any(row[k] != view[k] for k in settings):
            raise ValueError("inconsistent perturbation viewport or measurement settings")
        ref = (int(row["reference_exponent_bits"]), int(row["reference_mantissa_bits"]))
        exponent = int(row["pixel_exponent_bits"])
        p = int(row["pixel_mantissa_bits"])
        series = groups.setdefault(ref, {}).setdefault(exponent, {})
        if p in series:
            raise ValueError(f"duplicate perturbation scenario {ref}, {exponent}, {p}")
        spatial = int(row["within_tolerance_pixels"])
        certified = int(row["count_certified_pixels"])
        mismatch = int(row["count_mismatch_pixels"])
        unresolved = int(row["count_unresolved_pixels"])
        resolved = int(row["sample_resolved"])
        error = row["sample_max_error"]
        if (pixels <= 0 or int(row["pixels"]) != pixels or not 0 <= spatial <= pixels
                or min(certified, mismatch, unresolved) < 0 or certified + mismatch + unresolved != pixels
                or not 0 <= resolved <= samples or bool(error) != bool(resolved)):
            raise ValueError("invalid perturbation coverage or sample counts")
        series[p] = (100 * spatial / pixels, 100 * certified / pixels,
                     int(error) if error else math.nan, resolved, int(row["common_prefix_min"]))

    # A deep scene can leave every capped count unresolved. Show the proved
    # survival horizon in that case so the chart still conveys orbit evidence.
    show_prefix = all(int(row["count_unresolved_pixels"]) == pixels
                      and int(row["sample_resolved"]) == 0 for row in rows)
    columns = 3 if samples or show_prefix else 2
    fig, axes = plt.subplots(len(groups), columns, squeeze=False,
                             figsize=(4.2 * columns, 3.6 * len(groups)), layout="constrained")
    for panels, (ref, series) in zip(axes, sorted(groups.items())):
        tested = sorted({p for values in series.values() for p in values})
        for curve, (exponent, values) in enumerate(sorted(series.items())):
            widths = sorted(values)
            for index, ax in enumerate(panels):
                metric = 4 if show_prefix and index == 2 else index
                ax.plot(widths, [values[p][metric] for p in widths],
                        marker=("o", "s", "^", "D")[curve % 4], markerfacecolor="none",
                        markersize=max(4, 8 - curve), label=f"{exponent} exponent bits")
            if samples and not show_prefix:
                for p in widths:
                    if values[p][3]:
                        panels[2].annotate(f"{values[p][3]}/{samples}", (p, values[p][2]),
                                           xytext=(0, 5), textcoords="offset points", fontsize=8)
        titles = ("Within spatial tolerance (%)", "Count certified within one (%)",
                  "Proved common prefix (iterations)" if show_prefix else "Largest resolved sample error (iterations)")
        for index, ax in enumerate(panels):
            ax.set(xlabel="Working mantissa bits", title=titles[index])
            ax.set_xlim(tested[0] - 1, tested[-1] + 1)
            if len(tested) <= 12:
                ax.set_xticks(tested)
            if index < 2:
                ax.set_ylim(-2, 102)
            ax.grid(axis="y", alpha=.25)
        panels[0].set_ylabel(f"Reference: {ref[0]} exponent, {ref[1]} mantissa bits")
        panels[0].legend()
        if samples and not any(value[3] for data in series.values() for value in data.values()):
            if not show_prefix:
                panels[2].set_yticks([])
            panels[2].text(.98, .05, f"0/{samples} sample counts resolved", ha="right",
                           transform=panels[2].transAxes)
    fig.suptitle(f"Perturbation precision · {view['width']} × {view['height']} · "
                 f"cap {int(view['max_iterations']):,} · {view['tolerance_pixels']} pixel tolerance")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def draw(path: Path, output: Path, statistic: str | None) -> None:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if "pixel_mantissa_bits" in (reader.fieldnames or []):
            if statistic is not None:
                raise ValueError("--statistic applies only to direct escape-count CSVs")
            rows = list(reader)
            if not rows:
                raise ValueError("the CSV contains no precision results")
            draw_perturb(rows, output)
            return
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
