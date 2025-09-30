# agents/station_data_missing_agent.py
import pandas as pd
import numpy as np
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


class StationDataMissingAgent:
    def __init__(self):
        self.df_all = None
        self.elements = None

    def load_station_data(self, file_path, file_type="csv"):
        """Load station data and reshape into long format with month detection."""
        import pandas as pd

        if file_type == "xlsx":
            xl = pd.ExcelFile(file_path)
            sheets = xl.sheet_names
            df_list = [pd.read_excel(file_path, sheet_name=sheet) for sheet in sheets]
        elif file_type == "csv":
            df_list = [pd.read_csv(file_path)]
        else:
            raise ValueError("Unsupported file type")

        df_all = pd.concat(df_list, ignore_index=True)

        # Normalize column names
        df_all.columns = df_all.columns.astype(str).str.strip().str.upper()

        # Detect month column
        month_col_candidates = ["MO", "MONTH", "MO."]
        month_col = next((col for col in month_col_candidates if col in df_all.columns), None)

        if month_col is None:
            raise ValueError("No month column detected in dataset. Expected 'MO', 'mo', or 'Month'.")

        # Identify day columns
        day_cols = [
            col for col in df_all.columns
            if col not in ["NAME", "ELEMENT", "YEAR", month_col] and col.isdigit()
        ]

        if not day_cols:
            raise ValueError("No day columns detected in the dataset.")

        # Reshape to long format
        df_long = df_all.melt(
            id_vars=["NAME", "ELEMENT", "YEAR", month_col],
            value_vars=day_cols,
            var_name="DAY",
            value_name="VALUE"
        )

        # Ensure correct types
        df_long["YEAR"] = df_long["YEAR"].astype(int)
        df_long["DAY"] = df_long["DAY"].astype(int)
        df_long.rename(columns={month_col: "MONTH"}, inplace=True)

        self.df_all = df_long
        self.elements = df_long["ELEMENT"].unique()

        return self.df_all, self.elements



    def summarize_dataset(self):
        """Summarize station dataset with full date format and missing %."""
        summary = []

        for station in self.df_all["NAME"].unique():
            station_df = self.df_all[self.df_all["NAME"] == station]
            row = {"Station": station}

            for element in station_df["ELEMENT"].unique():
                elem_df = station_df[station_df["ELEMENT"] == element]

                # Missing percentage
                total = elem_df["VALUE"].size
                missing = elem_df["VALUE"].isna().sum()
                missing_pct = (missing / total) * 100 if total > 0 else np.nan

                # Start and End date
                if "YEAR" in elem_df.columns and "MONTH" in elem_df.columns and "DAY" in elem_df.columns:
                    elem_df["DATE"] = pd.to_datetime(
                        elem_df[["YEAR", "MONTH", "DAY"]],
                        errors="coerce"
                    )
                    elem_df = elem_df.dropna(subset=["DATE"])
                    if not elem_df.empty:
                        start_date = elem_df["DATE"].min().strftime("%d-%m-%Y")
                        end_date = elem_df["DATE"].max().strftime("%d-%m-%Y")
                    else:
                        start_date = end_date = "N/A"
                else:
                    years = elem_df["YEAR"].unique()
                    start_date = f"01-01-{int(years.min())}" if len(years) > 0 else "N/A"
                    end_date = f"31-12-{int(years.max())}" if len(years) > 0 else "N/A"

                row[f"{element} Start Date"] = start_date
                row[f"{element} End Date"] = end_date
                row[f"{element} Missing %"] = round(missing_pct, 2)

            summary.append(row)

        return pd.DataFrame(summary)


    def recommend_time_range(self, min_years=20):
        """Find best consecutive time range with least missing data."""
        df = self.df_all.copy()
        coverage = df.groupby(["YEAR", "ELEMENT"])["VALUE"].apply(lambda x: x.notna().mean()).unstack()
        coverage["avg_coverage"] = coverage.mean(axis=1)

        # Search for consecutive periods with min missing
        best_start = None
        best_end = None
        best_score = 0
        years = coverage.index.sort_values()

        for i in range(len(years) - min_years + 1):
            candidate_range = years[i:i + min_years]
            avg_cov = coverage.loc[candidate_range, "avg_coverage"].mean()
            if avg_cov > best_score:
                best_score = avg_cov
                best_start = candidate_range.min()
                best_end = candidate_range.max()

        if best_start and best_end:
            return (best_start, best_end), round(100 - best_score * 100, 2)
        return None, None

    def plot_missing_coverage(self, selected_range=None):
        if not hasattr(self, "df_all") or self.df_all is None:
            raise ValueError("Station data not loaded.")

        df = self.df_all.copy()

        # Filter by selected range
        if selected_range:
            df = df[(df["YEAR"] >= selected_range[0]) & (df["YEAR"] <= selected_range[1])]
            if df.empty:
                raise ValueError("No data available in the selected time range.")

        # Detect day columns (accept integers and strings that represent days)
        day_cols = [col for col in df.columns if str(col).isdigit() or str(col).lower().startswith("day")]
        if not day_cols:
            raise ValueError("No day columns detected in the dataset. Ensure day columns exist.")

        elements = df["ELEMENT"].unique()
        num_elements = len(elements)

        ncols = 1
        nrows = int(np.ceil(num_elements / ncols))
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 4 * nrows))
        axes = np.atleast_1d(axes)

        for i, elem in enumerate(elements):
            ax = axes[i]
            df_elem = df[df["ELEMENT"] == elem].copy()

            if df_elem.empty:
                ax.text(0.5, 0.5, "No data", ha="center", va="center")
                continue

            # Count days with data per station/year
            df_elem["Days_with_data"] = df_elem[day_cols].notna().sum(axis=1)
            pvt = df_elem.pivot_table(index="NAME", columns="YEAR", values="Days_with_data", aggfunc="sum").fillna(0)

            if pvt.empty:
                ax.text(0.5, 0.5, "No coverage", ha="center", va="center")
                continue

            years = pvt.columns
            days_in_year = pd.Series(
                index=years, data=[366 if pd.Timestamp(f"{y}-12-31").is_leap_year else 365 for y in years]
            )
            coverage_pct = (pvt.div(days_in_year, axis=1) * 100).clip(0, 100)

            cmap = mcolors.LinearSegmentedColormap.from_list("white_blue", ["white", "blue"])
            im = ax.imshow(coverage_pct.values, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=100)

            ax.set_yticks(np.arange(len(pvt.index)))
            ax.set_yticklabels(pvt.index)
            ax.set_xticks(np.arange(len(years)))
            ax.set_xticklabels(years, rotation=90)
            ax.set_title(f"{elem} — Missing Coverage", fontsize=14)
            ax.set_xlabel("Year")
            ax.set_ylabel("Station")

        # Colorbar
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(im, cax=cbar_ax, label="% of days with data")

        plt.tight_layout(rect=[0, 0, 0.9, 1])
        return fig


    def fill_missing_data(self, df_all, mask_fraction=0.1):
        import numpy as np
        import pandas as pd

        # Detect month column
        month_col_candidates = ["MO", "mo", "Month", "month"]
        month_col = None
        for col in month_col_candidates:
            if col in df_all.columns:
                month_col = col
                break
        if month_col is None:
            raise ValueError("No month column detected in dataset. Expected 'MO', 'mo', or 'Month'.")

        results = []
        metrics_list = []
        reasoning_list = []

        groups = df_all.groupby(["NAME", "ELEMENT"])

        for (name, elem), group in groups:
            subset = group.copy()
            subset["MONTH"] = subset[month_col]

            day_cols = [col for col in subset.columns if str(col).isdigit()]
            if not day_cols:
                raise ValueError("No day columns detected in the dataset.")

            # Detect monthly missingness
            monthly_missing = (
                subset.groupby(["YEAR", "MONTH"])[day_cols]
                .apply(lambda df: df.isna().all().all())
                .reset_index(name="MissingMonth")
            )
            long_missing_months = monthly_missing[monthly_missing["MissingMonth"]].groupby("YEAR").size()

            if len(long_missing_months) > 2:
                method_used = "monthly_climatology"
                reasoning = (
                    f"Station {name}, Element {elem}: Multiple months missing. "
                    "Using monthly climatology to fill missing values."
                )
                climatology = subset[day_cols].mean()
                for day in day_cols:
                    subset[day] = subset.apply(
                        lambda row: climatology[day] if pd.isna(row[day]) else row[day],
                        axis=1
                    )
                subset["VALUE_IMPUTED"] = subset[day_cols].mean(axis=1)

            else:
                method_used = "iterative_daily"
                reasoning = (
                    f"Station {name}, Element {elem}: Daily missing gaps detected. "
                    "Using Iterative Imputer with Random Forest."
                )

                from sklearn.experimental import enable_iterative_imputer
                from sklearn.impute import IterativeImputer
                from sklearn.ensemble import RandomForestRegressor

                imp_df = subset[day_cols].copy()
                mask = imp_df.notna() & (np.random.rand(*imp_df.shape) < mask_fraction)
                imp_df = imp_df.mask(mask)

                rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
                imp = IterativeImputer(estimator=rf, max_iter=5, initial_strategy="mean", random_state=42)

                try:
                    imputed = imp.fit_transform(imp_df)
                    for i, day in enumerate(day_cols):
                        subset[day] = imputed[:, i]
                    subset["VALUE_IMPUTED"] = subset[day_cols].mean(axis=1)
                except MemoryError:
                    subset["VALUE_IMPUTED"] = subset[day_cols].mean(axis=1)

            coverage_before = subset[day_cols].notna().sum().sum() / (len(subset) * len(day_cols)) * 100
            coverage_after = subset[day_cols].notna().sum().sum() / (len(subset) * len(day_cols)) * 100

            metrics_list.append({
                "NAME": name,
                "ELEMENT": elem,
                "Method": method_used,
                "Coverage Before (%)": round(coverage_before, 2),
                "Coverage After (%)": round(coverage_after, 2),
            })

            reasoning_list.append(reasoning)
            results.append(subset)

        df_long_imputed = pd.concat(results, ignore_index=True)
        metrics_df = pd.DataFrame(metrics_list)

        return df_long_imputed, metrics_df, reasoning_list




