import geopandas as gpd
basin_path = r"E:\kidi\Review papers\Phd data\Paper_three\spatial-eto-reasoning\Data\Awash Bain shape\Awash_basin_border.shp"
basin = gpd.read_file(basin_path)
print(basin.head())