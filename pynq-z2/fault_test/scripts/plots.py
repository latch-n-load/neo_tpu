import argparse
import glob
import os
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- General Configuration ---
DEFAULT_MODE = "bar"  # Options: "column", "bar", "both"
CSV_DIR = "../results/"        # Path to the folder containing CSV files
COLUMN_PLOT_DIR = "../plots_column/"
BAR_PLOT_DIR = "../plots_bar/"

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
IMAGE_SCALE = 2

# --- Column Mode (Vertical Column Subplots) Configuration ---
SUBPLOT_1_WIDTH = 1 / 3
SUBPLOT_2_WIDTH = 2 / 3

COLUMN_COLOR_MAP = {
    "Matches Golden FV": "#2ca02c",      # Green (Pass)
    "One or more faults": "#d62728",     # Red
    "False Perfect FV": "#ff7f0e",       # Orange
    "No result obtained": "#7f7f7f",     # Grey
    "Hardware Exception": "#9467bd",     # Purple
    "Invalid UART Payload": "#8c564b",   # Brown
}

TEST_RESULT_COLORS = {
    "Pass": "#2ca02c",
    "Fail": "#d62728",
}

# --- Bar Mode (Horizontal Bar Chart) Configuration ---
BASE_FONT_SIZE = 25
TITLE_FONT_SIZE = BASE_FONT_SIZE + 6
SUBTITLE_FONT_SIZE = BASE_FONT_SIZE - 2
AXIS_TITLE_FONT_SIZE = BASE_FONT_SIZE + 2
TICK_FONT_SIZE = BASE_FONT_SIZE + 16
BAR_TEXT_FONT_SIZE = BASE_FONT_SIZE + 16
BAR_COUNT_FONT_SIZE = max(10, BASE_FONT_SIZE + 16)

BAR_COLOR_MAP = {
    "Matches Golden FV": "#2ca02c",
    "One or more faults": "#326dec",
    "False Perfect FV": "#ff7f0e",
    "No result obtained": "#679258",
    "Hardware Exception": "#df4040",
    "Invalid UART Payload": "#7f7f7f",
}


def parse_subtitle(basename):
    """Parse phase and design metadata from the CSV filename."""
    lower_base = basename.lower()

    # 1. Check Phase
    if "ph1" in lower_base:
        phase_desc = ".BIT corruption using .LL"
    elif "ph2" in lower_base:
        phase_desc = ".BIT corruption using .EBD"
    elif "ph3" in lower_base:
        phase_desc = "Random corruption in .BIT"
    else:
        phase_desc = "Unknown Phase"

    # 2. Check Design
    if "neo_extbus_tpu" in lower_base:
        design_desc = "TinyTPU connected via AXI to NEORV32"
    elif "neo_cfs_tpu" in lower_base:
        design_desc = "TinyTPU integrated as CFS to NEORV32"
    elif "cfsinst" in lower_base or "tpu_v_0_0_1" in lower_base:
        design_desc = "Targeted TPU Corruption"
    else:
        design_desc = "Unknown Design"

    return f"{phase_desc} | {design_desc}"


def get_fail_counts(df):
    """Return sorted failure category counts and total failures."""
    df_fail = df[df["Test_Result"] == "Fail"]
    ri_counts = df_fail["Result_Info"].value_counts().reset_index()
    ri_counts.columns = ["Result_Info", "Count"]
    ri_counts = ri_counts.sort_values(by="Count", ascending=False)
    return ri_counts, ri_counts["Count"].sum()


def build_column_figure(df, basename, subtitle):
    """Build two-subplot vertical column chart (Pass/Fail + Failure breakdown)."""
    # Subplot 1: Test_Result
    tr_counts = df["Test_Result"].value_counts().reset_index()
    tr_counts.columns = ["Test_Result", "Count"]
    tr_total = tr_counts["Count"].sum()
    tr_counts["Text"] = tr_counts["Count"].apply(
        lambda x: f"<b>{(x / tr_total) * 100:.1f}%</b><br><span style='font-size: 10px'>({x})</span>"
    )

    # Subplot 2: Result_Info for Failures Only
    ri_counts, ri_total = get_fail_counts(df)
    if ri_total > 0:
        ri_counts["Text"] = ri_counts["Count"].apply(
            lambda x: f"<b>{(x / ri_total) * 100:.1f}%</b><br><span style='font-size: 10px'>({x})</span>"
        )
    else:
        ri_counts["Text"] = []

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[SUBPLOT_1_WIDTH, SUBPLOT_2_WIDTH],
        subplot_titles=("Test_results", "Result_info for Fail"),
    )

    for _, row in tr_counts.iterrows():
        fig.add_trace(
            go.Bar(
                x=[row["Test_Result"]],
                y=[row["Count"]],
                name=row["Test_Result"],
                text=[row["Text"]],
                textposition="auto",
                marker_color=TEST_RESULT_COLORS.get(row["Test_Result"], "#333333"),
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    for _, row in ri_counts.iterrows():
        cat = row["Result_Info"]
        fig.add_trace(
            go.Bar(
                x=[cat],
                y=[row["Count"]],
                name=cat,
                text=[row["Text"]],
                textposition="auto",
                marker_color=COLUMN_COLOR_MAP.get(cat, "#333333"),
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        title=dict(
            text=(
                f"<b>Fault Injection Campaign Results: {basename}</b>"
                f"<br>"
                f"<span style='font-size: 15px; color: #2E3A4B;'>{subtitle}</span>"
            ),
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        margin=dict(l=50, r=50, t=130, b=50),
    )

    fig.update_yaxes(title_text="Occurrences", row=1, col=1)
    fig.update_xaxes(title_text="Result", row=1, col=1)
    fig.update_yaxes(title_text="Occurrences", row=1, col=2)
    fig.update_xaxes(title_text="Fault Category", row=1, col=2)

    return fig


def build_bar_figure(df, basename, subtitle):
    """Build single horizontal bar chart (Failure breakdown with large fonts)."""
    ri_counts, ri_total = get_fail_counts(df)
    if ri_total > 0:
        ri_counts["Text"] = ri_counts["Count"].apply(
            lambda x: (
                f" <b>{(x / ri_total) * 100:.1f}% "
                f"<span style='font-size: {BAR_COUNT_FONT_SIZE}px'>({x})</span></b>"
            )
        )
    else:
        ri_counts["Text"] = []

    fig = go.Figure(
        go.Bar(
            x=ri_counts["Count"],
            y=ri_counts["Result_Info"],
            orientation="h",
            text=ri_counts["Text"],
            textposition="outside",
            width=0.5,
            textfont=dict(size=BAR_TEXT_FONT_SIZE, weight="bold"),
            cliponaxis=False,
            marker_color=[BAR_COLOR_MAP.get(cat, "#333333") for cat in ri_counts["Result_Info"]],
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(
            text=(
                f"<b>Fault Injection Campaign Results: {basename}</b>"
                f"<br>"
                f"<span style='font-size: {SUBTITLE_FONT_SIZE}px; color: #2E3A4B;'>{subtitle}</span>"
            ),
            font=dict(size=TITLE_FONT_SIZE),
            x=0.5,
            xanchor="center",
        ),
        bargap=0.02,
        font=dict(size=BASE_FONT_SIZE),
        template="plotly_white",
        margin=dict(l=40, r=140, t=110 + BASE_FONT_SIZE, b=60),
    )

    xaxis_cfg = dict(
        visible=False,
        title_text="<b>Occurrences</b>",
        title_font=dict(size=AXIS_TITLE_FONT_SIZE, weight="bold"),
        tickfont=dict(size=TICK_FONT_SIZE, weight="bold"),
        automargin=True,
    )
    if ri_total > 0:
        xaxis_cfg["range"] = [0, ri_counts["Count"].max() * 1.45]

    fig.update_xaxes(**xaxis_cfg)
    fig.update_yaxes(
        title_text="",
        showgrid=False,
        zeroline=False,
        tickfont=dict(size=TICK_FONT_SIZE, weight="bold"),
        autorange="reversed",
        automargin=True,
    )

    return fig


def main():
    parser = argparse.ArgumentParser(description="Generate fault injection plots from CSV files.")
    parser.add_argument(
        "-m", "--mode",
        choices=["column", "bar", "both"],
        default=DEFAULT_MODE,
        help="Chart style to generate: 'column' subplots, horizontal 'bar(s)', or 'both'.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Also display interactive plots in the browser.",
    )
    args = parser.parse_args()

    csv_files = glob.glob(os.path.join(CSV_DIR, "*.csv"))
    if not csv_files:
        print(f"[!] No CSV files found in {CSV_DIR}")
        return

    modes_to_run = ["column", "bar"] if args.mode == "both" else [args.mode]

    for file in csv_files:
        basename = os.path.basename(file)
        stem = os.path.splitext(basename)[0]
        subtitle = parse_subtitle(basename)
        df = pd.read_csv(file)
        print(f"[*] Processing {basename}...")

        for mode in modes_to_run:
            if mode == "column":
                fig = build_column_figure(df, basename, subtitle)
                out_dir = COLUMN_PLOT_DIR
            else:
                fig = build_bar_figure(df, basename, subtitle)
                out_dir = BAR_PLOT_DIR

            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"plot_{stem}.png")
            fig.write_image(out_path, width=IMAGE_WIDTH, height=IMAGE_HEIGHT, scale=IMAGE_SCALE)
            print(f" -> Saved {out_path}")

            if args.show:
                fig.show()


if __name__ == "__main__":
    main()