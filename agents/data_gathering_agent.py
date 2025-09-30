import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point


class DataGatheringAgent:
    def __init__(self):
        self.basin = None
        self.variable_map = {
            'T2M_MAX': 'TMPMAX',
            'T2M_MIN': 'TMPMIN',
            'WS2M': 'WINDLY',
            'ALLSKY_SFC_SW_DWN': 'SUNHRS',
            'RH2M': 'RELHUM'
        }

    def load_basin(self, shapefile_path):
        """Load the basin shapefile"""
        self.basin = gpd.read_file(shapefile_path)
        return self.basin

    def _generate_grid(self):
        """Generate grid points inside the basin polygon"""
        minx, miny, maxx, maxy = self.basin.total_bounds
        grid_spacing = 0.05  # degrees (~5 km)

        x_coords = np.arange(minx, maxx, grid_spacing)
        y_coords = np.arange(miny, maxy, grid_spacing)
        points = [Point(x, y) for x in x_coords for y in y_coords]
        grid_gdf = gpd.GeoDataFrame(geometry=points, crs=self.basin.crs)

        # Keep only points inside the basin polygon
        grid_gdf = grid_gdf.set_geometry("geometry")
        return grid_gdf[grid_gdf.within(self.basin.unary_union)]

    def gather_data(self, variables, start_date, end_date, aggregation="daily"):
        """
        Gather multiple variables for the basin grid.
        
        variables: list of variable names (can be external or internal names)
        """
        if self.basin is None:
            raise ValueError("Basin shapefile not loaded.")

        normalized_vars = [self.variable_map.get(v, v) for v in variables]
        grid_gdf = self._generate_grid()
        data_frames = []

        # Create date range based on aggregation
        if aggregation == "daily":
            dates = pd.date_range(start=start_date, end=end_date, freq="D")
        elif aggregation == "monthly":
            dates = pd.date_range(start=start_date, end=end_date, freq="M")
        elif aggregation == "yearly":
            dates = pd.date_range(start=start_date, end=end_date, freq="Y")
        else:
            dates = pd.date_range(start=start_date, end=end_date, freq="D")

        for variable in normalized_vars:
            for date in dates:
                df = grid_gdf.copy()

                # Generate simulated values
                if variable == "TMPMAX":
                    values = np.random.uniform(25, 40, len(df))
                elif variable == "TMPMIN":
                    values = np.random.uniform(15, 25, len(df))
                elif variable == "WINDLY":
                    values = np.random.uniform(1, 10, len(df))
                elif variable == "SUNHRS":
                    values = np.random.uniform(4, 12, len(df))
                elif variable == "RELHUM":
                    values = np.random.uniform(40, 90, len(df))
                else:
                    values = np.random.uniform(0, 1, len(df))

                df['variable'] = variable
                df['value'] = values
                df['date'] = date
                df['aggregation'] = aggregation

                data_frames.append(df)

        result = pd.concat(data_frames, ignore_index=True)

        # Ensure CRS is set for GeoDataFrame
        if not isinstance(result, gpd.GeoDataFrame):
            result = gpd.GeoDataFrame(result, geometry="geometry", crs=self.basin.crs)

        return self.basin, result
