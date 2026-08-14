from __future__ import annotations

from pathlib import Path


class LaTeXExporter:
    @staticmethod
    def results_to_table(results_dict: dict, caption: str, label: str) -> str:
        if not results_dict:
            return ""
        experiments = list(results_dict.keys())
        metrics = list(next(iter(results_dict.values())).keys())
        best = {}
        for m in metrics:
            vals = [results_dict[e].get(m, float("-inf")) for e in experiments]
            best[m] = max(v for v in vals if isinstance(v, (int, float)))

        header = " & ".join(["Experiment"] + metrics) + " \\\\"
        rows = []
        for exp in experiments:
            cells = [exp.replace("_", "\\_")]
            for m in metrics:
                v = results_dict[exp].get(m, float("nan"))
                cell = f"\\textbf{{{v:.3f}}}" if isinstance(v, float) and abs(v - best.get(m, float("nan"))) < 1e-9 else (f"{v:.3f}" if isinstance(v, float) else str(v))
                cells.append(cell)
            rows.append("    " + " & ".join(cells) + " \\\\")

        col_spec = "l" + "c" * len(metrics)
        return (
            f"\\begin{{table}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\begin{{tabular}}{{{col_spec}}}\n\\toprule\n    {header}\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n"
        )

    @staticmethod
    def save_table(latex_str: str, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(latex_str)
