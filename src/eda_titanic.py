from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

DATA_PATH = Path("data/train.csv")
OUTPUT_DIR = Path("outputs")


def load_data(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path)
    else:
        df = sns.load_dataset("titanic")
    return df


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if {"SibSp", "Parch"}.issubset(out.columns):
        out["FamilySize"] = out["SibSp"].fillna(0) + out["Parch"].fillna(0) + 1
    elif {"sibsp", "parch"}.issubset(out.columns):
        out["FamilySize"] = out["sibsp"].fillna(0) + out["parch"].fillna(0) + 1

    if "Fare" in out.columns:
        out["Fare_log1p"] = np.log1p(out["Fare"].clip(lower=0))
    elif "fare" in out.columns:
        out["Fare_log1p"] = np.log1p(out["fare"].clip(lower=0))
    return out


def print_summary_stats(df: pd.DataFrame) -> None:
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    print("Data types:")
    print(df.dtypes, "\n")

    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print("Missing values:")
    print(missing[missing["missing_count"] > 0], "\n")

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print("Numeric summary (count, mean, std, min, 25%, 50%, 75%, max):")
    print(df[num_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(3), "\n")

    skew_df = pd.DataFrame({
        "mean": df[num_cols].mean(),
        "median": df[num_cols].median(),
        "skewness": df[num_cols].skew(),
    }).round(3)
    print("Skewness check (mean vs. median & Fisher skewness):")
    print(skew_df, "\n")


def save_plots(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    target_col = "Survived" if "Survived" in df.columns else ("survived" if "survived" in df.columns else None)
    age_col = "Age" if "Age" in df.columns else ("age" if "age" in df.columns else None)
    fare_col = "Fare" if "Fare" in df.columns else ("fare" if "fare" in df.columns else None)
    pclass_col = "Pclass" if "Pclass" in df.columns else ("pclass" if "pclass" in df.columns else None)
    sex_col = "Sex" if "Sex" in df.columns else ("sex" if "sex" in df.columns else None)

    # 1. Histograms for key numeric features
    plot_nums = [c for c in [age_col, fare_col, "FamilySize", "Fare_log1p"] if c and c in df.columns]
    if plot_nums:
        fig, axes = plt.subplots(1, len(plot_nums), figsize=(5 * len(plot_nums), 4))
        if len(plot_nums) == 1:
            axes = [axes]
        for ax, col in zip(axes, plot_nums):
            sns.histplot(df[col].dropna(), kde=True, bins=25, ax=ax, color="#2b6cb0")
            ax.set_title(f"Distribution of {col}")
        plt.tight_layout()
        plt.savefig(out_dir / "histograms_numeric.png", dpi=150)
        plt.close()

    # 2. Boxplots (overall & grouped by class/survival)
    if age_col and fare_col:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        sns.boxplot(data=df, y=age_col, x=pclass_col if pclass_col else None, ax=axes[0], palette="Set2")
        axes[0].set_title(f"{age_col} Boxplot" + (f" by {pclass_col}" if pclass_col else ""))

        sns.boxplot(data=df, y=fare_col, x=pclass_col if pclass_col else None, ax=axes[1], palette="Set3")
        axes[1].set_title(f"{fare_col} Boxplot (Raw)" + (f" by {pclass_col}" if pclass_col else ""))
        plt.tight_layout()
        plt.savefig(out_dir / "boxplots_numeric.png", dpi=150)
        plt.close()

    # 3. Correlation heatmap
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] >= 2:
        corr = num_df.corr(numeric_only=True)
        print("Top correlations with target:" if target_col else "Correlation matrix:")
        if target_col and target_col in corr.columns:
            print(corr[target_col].sort_values(ascending=False).round(3), "\n")
        else:
            print(corr.round(3), "\n")

        plt.figure(figsize=(9, 7))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5)
        plt.title("Numeric Feature Correlation Matrix")
        plt.tight_layout()
        plt.savefig(out_dir / "correlation_heatmap.png", dpi=150)
        plt.close()

    # 4. Pairplot on core numeric features
    pair_cols = [c for c in [age_col, fare_col, "FamilySize", target_col] if c and c in df.columns]
    if len(pair_cols) >= 3:
        pair_df = df[pair_cols].dropna()
        pair_grid = sns.pairplot(
            pair_df,
            hue=target_col if target_col in pair_df.columns else None,
            diag_kind="kde",
            corner=True,
        )
        pair_grid.savefig(out_dir / "pairplot_numeric.png", dpi=120)
        plt.close("all")

    # 5. Group patterns & anomaly check (zero fares + survival breakdown)
    if fare_col:
        zero_fare_count = int((df[fare_col] == 0).sum())
        max_fare = float(df[fare_col].max())
        print(f"Anomaly check -> Zero-fare rows: {zero_fare_count} | Max {fare_col}: {max_fare:.2f}\n")

    if target_col and sex_col and pclass_col:
        rates = df.groupby([pclass_col, sex_col], observed=False)[target_col].mean().unstack()
        print("Survival rate by class and sex:")
        print((rates * 100).round(2), "\n")

        fig = px.bar(
            rates.reset_index().melt(id_vars=pclass_col, var_name=sex_col, value_name="survival_rate"),
            x=pclass_col,
            y="survival_rate",
            color=sex_col,
            barmode="group",
            title="Survival Rate by Passenger Class and Sex",
            labels={"survival_rate": "Survival Rate"},
        )
        fig.write_html(out_dir / "survival_by_class_sex.html")


def main() -> None:
    df = add_derived_columns(load_data(DATA_PATH))
    print_summary_stats(df)
    save_plots(df, OUTPUT_DIR)
    print(f"EDA complete. Artifacts saved to '{OUTPUT_DIR.resolve()}'.")


if __name__ == "__main__":
    main()