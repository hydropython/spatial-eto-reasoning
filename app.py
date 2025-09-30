import streamlit as st
from agents.data_gathering_agent import DataGatheringAgent
from agents.station_data_missing_agent import StationDataMissingAgent
import geopandas as gpd
import matplotlib.pyplot as plt
import os, tempfile, zipfile
import pandas as pd
import math
import mimetypes

st.title("Spatial ET₀ Data Analysis & Missing Data Management")

##########################
# Data Gathering Agent
##########################
st.header("1️⃣ Data Gathering Agent")

agent = DataGatheringAgent()

uploaded_file = st.file_uploader(
    "Upload Basin Shapefile (.zip containing .shp, .shx, .dbf, etc.)", type=["zip"]
)

basin = None
if uploaded_file:
    with tempfile.TemporaryDirectory() as tmpdir:
        zf_path = os.path.join(tmpdir, "basin.zip")
        with open(zf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with zipfile.ZipFile(zf_path, "r") as zip_ref:
            zip_ref.extractall(tmpdir)

        shp_files = [f for f in os.listdir(tmpdir) if f.endswith(".shp")]
        if shp_files:
            basin_shp = os.path.join(tmpdir, shp_files[0])
            basin = agent.load_basin(basin_shp)
            st.success("✅ Basin shapefile loaded successfully!")
        else:
            st.error("❌ No .shp file found in the uploaded ZIP.")

if basin is not None:
    variables = st.multiselect(
        "Choose climate variables:",
        ["TMPMAX", "TMPMIN", "WINDLY", "SUNHRS", "RELHUM", "PRECIP"]
    )

    if variables:
        start_date = st.date_input("Start date")
        end_date = st.date_input("End date")
        frequency = st.selectbox("Choose frequency:", ["daily", "monthly", "yearly"])
        output_choice = st.radio("Choose output format:", ["Map", "CSV", "Time Series"])
        show_basin_data = st.checkbox("Show Basin Shape Data")

        if st.button("Run Data Gathering"):
            results = {}
            time_series_data = pd.DataFrame()

            for var in variables:
                basin_data, variable_data = agent.gather_data([var], start_date, end_date, frequency)
                results[var] = variable_data
                time_series_data[var] = variable_data.groupby("date")["value"].mean()

            if show_basin_data:
                st.write("### Basin Shape Data")
                st.dataframe(basin)

            if output_choice == "Map":
                n = len(variables)
                cols = min(3, n)
                rows = math.ceil(n / cols)

                fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 8 * rows), constrained_layout=True)

                if n == 1:
                    axes = [[axes]]
                elif rows == 1:
                    axes = [axes]

                for idx, var in enumerate(variables):
                    r, c = divmod(idx, cols)
                    ax = axes[r][c] if rows > 1 else axes[c]

                    basin.boundary.plot(ax=ax, color="black", linewidth=1)
                    results[var].plot(column="value", ax=ax, cmap="viridis", markersize=10, legend=True)

                    unique_dates = results[var]["date"].dt.strftime('%Y-%m-%d').unique()
                    subtitle_date = unique_dates[0] if len(unique_dates) > 0 else ""
                    ax.set_title(f"{var} ({frequency.capitalize()}) — {subtitle_date}", fontsize=12)

                for idx in range(n, rows * cols):
                    r, c = divmod(idx, cols)
                    ax = axes[r][c] if rows > 1 else axes[c]
                    ax.axis("off")

                st.pyplot(fig)

            elif output_choice == "CSV":
                for var in variables:
                    csv_path = f"spatial_data_{var}_{frequency}.csv"
                    results[var].to_csv(csv_path, index=False)
                    st.download_button(
                        f"Download {var} CSV",
                        data=open(csv_path, "rb"),
                        file_name=csv_path
                    )

            elif output_choice == "Time Series":
                st.write("### Time Series Plot")
                fig, ax = plt.subplots(figsize=(12, 6))
                for var in variables:
                    if var in time_series_data.columns:
                        ax.plot(time_series_data.index, time_series_data[var], label=var)

                ax.set_xlabel("Time")
                ax.set_ylabel("Mean Value")
                ax.legend()
                plt.title(f"Time Series of Selected Variables ({frequency.capitalize()})")
                st.pyplot(fig)


# Station Data Missing Agent
##########################
import mimetypes
import streamlit as st
import pandas as pd
import numpy as np
from agents.station_data_missing_agent import StationDataMissingAgent

st.header("2️⃣ Station Data Missing Management")

missing_agent = StationDataMissingAgent()

station_file = st.file_uploader(
    "Upload Station Data (Excel or CSV)", type=["xlsx", "csv"]
)

if station_file:
    try:
        # Detect file type
        file_type = mimetypes.guess_type(station_file.name)[0]
        if station_file.name.endswith(".xlsx"):
            try:
                df_all, elements = missing_agent.load_station_data(station_file, file_type="xlsx")
            except ImportError:
                st.error("📌 Missing dependency: Install openpyxl (`pip install openpyxl`) to read Excel files.")
                st.stop()
        elif station_file.name.endswith(".csv"):
            df_all, elements = missing_agent.load_station_data(station_file, file_type="csv")
        else:
            st.error("Unsupported file format. Upload a CSV or XLSX file.")
            st.stop()

        st.success("✅ Station data loaded successfully!")

        # Dataset Summary
        st.subheader("📊 Missing Data Summary")
        summary_df = missing_agent.summarize_dataset()
        st.dataframe(summary_df)

        # Recommendation for best period
        st.subheader("📌 Recommended Time Range")
        rec_period, avg_missing = missing_agent.recommend_time_range(min_years=20)
        if rec_period:
            rec_start, rec_end = rec_period
            st.info(f"Recommended analysis period: **{rec_start} to {rec_end}** "
                    f"(average missing data: {round(avg_missing, 2)}%)")
        else:
            st.warning("No suitable period found with at least 20 consecutive years of data.")
            rec_start = rec_end = None

        # User choice on time range
        st.subheader("📅 Select Time Range for Missing Data Analysis")
        user_choice = st.radio(
            "Choose time range option:",
            ["Use all available data", "Specify custom time range", "Use recommended time range"]
        )

        if user_choice == "Specify custom time range":
            start_year = st.number_input(
                "Start year",
                min_value=int(summary_df.filter(like="Start Date").apply(lambda x: int(x.str[-4:])).min()),
                max_value=int(summary_df.filter(like="End Date").apply(lambda x: int(x.str[-4:])).max()),
                value=int(summary_df.filter(like="Start Date").apply(lambda x: int(x.str[-4:])).min())
            )
            end_year = st.number_input(
                "End year",
                min_value=start_year,
                max_value=int(summary_df.filter(like="End Date").apply(lambda x: int(x.str[-4:])).max()),
                value=int(summary_df.filter(like="End Date").apply(lambda x: int(x.str[-4:])).max())
            )
            selected_range = (start_year, end_year)
        elif user_choice == "Use recommended time range" and rec_period:
            selected_range = rec_period
        else:
            selected_range = None

        # Missing Data Coverage Map
        st.subheader("📈 Missing Data Coverage Map")
        fig = missing_agent.plot_missing_coverage(selected_range)
        st.pyplot(fig)

        # Missing Data Filling
        st.subheader("🔧 Missing Data Filling Methods")
        mask_fraction = st.slider("Mask fraction for evaluation", 0.01, 0.5, 0.1)
        if st.button("Run Missing Data Filling"):
            with st.spinner("Filling missing data..."):
                df_filled, metrics_df = missing_agent.fill_missing_data(df_all, mask_fraction)
            st.success("✅ Missing data filling completed!")

            st.write("### 📊 Imputation Metrics")
            st.dataframe(metrics_df)

            st.download_button(
                "Download Filled Data CSV",
                data=df_filled.to_csv(index=False).encode("utf-8"),
                file_name="filled_station_data.csv"
            )

    except Exception as e:
        st.error(f"Error: {e}")

else:
    st.info("📌 Please upload station data to start missing data analysis.")







