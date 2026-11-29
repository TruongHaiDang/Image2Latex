"""Render predicted LaTeX to PNG with MathText."""

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render_latex(latex, output_path):
    latex = latex.strip()
    if latex.startswith("$") and latex.endswith("$"):
        latex = latex.strip("$").strip()
    # MathText can parse whitespace after a script operator as the script itself.
    latex = re.sub(r"\\[^a-zA-Z]|([_^])\s+", lambda match: match[1] or match[0], latex)
    fig = plt.figure(figsize=(12, 3))
    try:
        fig.text(0.5, 0.5, f"${latex}$", fontsize=24, ha="center", va="center")
        fig.savefig(
            output_path, dpi=200, bbox_inches="tight",
            pad_inches=0.2, facecolor="white",
        )
    finally:
        plt.close(fig)
