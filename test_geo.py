import geopandas as gpd

gdf = gpd.read_file("karnataka_districts_with_population.geojson")
print(gdf.head())
print(gdf.columns)