from .config import Config
import csv
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class Plotter:
    def __init__(self, config: Config):
        self.config = config

    def plot(self) -> None:
        """Generate heatmap from CSV results."""
        csv_path = self.config.post_processed_path / "results.csv"

        if not csv_path.exists():
            print(f"CSV file not found: {csv_path}")
            print("Please run post-processing first to generate the CSV file.")
            return

        # Read CSV file
        methods = []
        datasets = []
        scores_matrix = []

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            datasets = header[1:-1]  # Exclude "Method" and "Average" columns

            for row in reader:
                method_name = row[0]
                methods.append(method_name)

                # Parse scores, convert "N/A" to NaN
                scores = []
                for score_str in row[1:-1]:  # Exclude method name and average
                    if score_str == "N/A":
                        scores.append(np.nan)
                    else:
                        scores.append(float(score_str))
                scores_matrix.append(scores)

        # Convert to numpy array
        scores_array = np.array(scores_matrix)

        # Create heatmap
        self._create_heatmap(scores_array, methods, datasets)

    def _create_heatmap(
        self, scores: np.ndarray, methods: list[str], datasets: list[str]
    ) -> None:
        """Create and save heatmap visualization with per-column color mapping."""
        # Set up the figure size based on data dimensions
        fig_width = max(12, len(datasets) * 0.6)
        fig_height = max(8, len(methods) * 0.5)

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))

        # Calculate column-wise relative differences from mean
        # Shape: (num_methods, num_datasets)
        normalized_scores = np.zeros_like(scores)

        for col_idx in range(scores.shape[1]):
            col_data = scores[:, col_idx]
            # Filter out NaN values for mean calculation
            valid_data = col_data[~np.isnan(col_data)]

            if len(valid_data) > 0:
                col_mean = np.mean(valid_data)
                # Calculate relative difference as percentage
                # (value - mean) / mean * 100
                if col_mean != 0:
                    normalized_scores[:, col_idx] = (
                        (col_data - col_mean) / col_mean * 100
                    )
                else:
                    normalized_scores[:, col_idx] = 0
            else:
                normalized_scores[:, col_idx] = 0

        # Clip to [-10, 10] range (10% is max color scale)
        normalized_scores = np.clip(normalized_scores, -10, 10)

        # Create heatmap with RdYlGn_r colormap (reversed)
        # RdYlGn_r: Green (low scores) -> Yellow (average) -> Red (high scores)
        im = ax.imshow(
            normalized_scores,
            cmap="RdYlGn_r",  # Reversed diverging colormap: green=worse, red=better
            aspect="auto",
            vmin=-10,
            vmax=10,
            interpolation="nearest",
        )

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(
            "Relative Difference from Column Mean (%)", rotation=270, labelpad=20
        )

        # Annotate cells with actual scores
        for i in range(len(methods)):
            for j in range(len(datasets)):
                score = scores[i, j]
                if not np.isnan(score):
                    # Determine text color based on background
                    norm_val = normalized_scores[i, j]
                    # Use white text for dark colors (extreme values), black for light colors
                    text_color = "white" if abs(norm_val) > 5 else "black"

                    ax.text(
                        j,
                        i,
                        f"{score:.2f}",
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=9,
                    )
                else:
                    ax.text(
                        j,
                        i,
                        "N/A",
                        ha="center",
                        va="center",
                        color="gray",
                        fontsize=9,
                    )

        # Set ticks and labels
        ax.set_xticks(np.arange(len(datasets)))
        ax.set_yticks(np.arange(len(methods)))
        ax.set_xticklabels(datasets, rotation=45, ha="right")
        ax.set_yticklabels(methods)

        # Add grid
        ax.set_xticks(np.arange(len(datasets)) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(methods)) - 0.5, minor=True)
        ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5)

        # Customize the plot
        ax.set_title(
            "LongBench Evaluation Results Heatmap\n(Color: Relative Difference from Column Mean)",
            fontsize=14,
            pad=15,
        )
        ax.set_xlabel("Datasets", fontsize=12)
        ax.set_ylabel("Methods", fontsize=12)

        # Adjust layout to prevent label cutoff
        plt.tight_layout()

        # Save the figure
        output_path = self.config.plot_path / "heatmap.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Heatmap saved to {output_path}")

        # Also save as PDF for better quality
        pdf_path = self.config.plot_path / "heatmap.pdf"
        plt.savefig(pdf_path, bbox_inches="tight")
        print(f"Heatmap (PDF) saved to {pdf_path}")

        plt.close()
