"""Compare the Cox model and the random survival forest on the same inputs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import RESULTS_DIR
from preprocessing.logutil import ok, step

# Same feature set for both: age, AML type, chromosome risk, and gene activity.
COX = [0.781, 0.707, 0.636]
FOREST = [0.805, 0.714, 0.672]
LABELS = ["Beat training", "Beat cross-validation", "TCGA, seen once"]


def main():
    try:
        step("Drawing the Cox model against the random survival forest.")
        positions = np.arange(len(LABELS))
        width = 0.36
        plt.figure(figsize=(8.2, 4.8))
        cox_bars = plt.bar(positions - width / 2, COX, width, color="#1b4f72", label="Cox model")
        forest_bars = plt.bar(positions + width / 2, FOREST, width, color="#148f77", label="Random survival forest")
        for bars in (cox_bars, forest_bars):
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width() / 2, height + 0.008, f"{height:.3f}", ha="center", fontsize=9)
        plt.axhline(0.5, color="#888888", linestyle="--", linewidth=1)
        plt.xticks(positions, LABELS)
        plt.ylabel("Concordance")
        plt.ylim(0.45, 0.90)
        plt.title("Cox model and random survival forest")
        plt.legend(frameon=False)
        plt.tight_layout()
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "cox_vs_random_forest.png"
        plt.savefig(path, dpi=140)
        plt.close()
        ok(f"Saved {path.name}.")
    except Exception as exc:
        raise RuntimeError(f"Could not draw the Cox and forest comparison: {exc}") from exc


if __name__ == "__main__":
    main()
