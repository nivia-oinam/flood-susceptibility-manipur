// =============================================================================
// Flood extent mapping - Sentinel-1 SAR change detection (Google Earth Engine)
// Adapted by: Oinam Nivia
// Original script: UN-SPIDER Recommended Practice - Flood mapping and damage
//                  assessment using Sentinel-1 SAR data in Google Earth Engine (2019)
// =============================================================================


// ---------------------------- PARAMETERS -------------------------------------

var before_start = '2017-06-15';
var before_end   = '2017-07-06';
// dates of the reference (dry) image, before the flood

var after_start  = '2017-07-08';
var after_end    = '2017-07-10';
// dates of the flood image

var polarization = 'VH';
// VH is more sensitive to flooding than VV
var pass_direction = 'DESCENDING';
// use the same orbit direction for both dates so the images are comparable
var difference_threshold = 1.25;
// after/before ratio above 1.25 is classed as flooded

var aoi = ee.FeatureCollection('users/your_username/study_area');
// study area boundary uploaded to GEE Assets (replace with your own asset path)


// ---------------------------- SENTINEL-1 DATA --------------------------------

var collection = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', polarization))
  .filter(ee.Filter.eq('orbitProperties_pass', pass_direction))
  .filter(ee.Filter.eq('resolution_meters', 10))
  .filterBounds(aoi)
  .select(polarization);
// Sentinel-1 GRD scenes: Interferometric Wide mode, 10 m, chosen polarization and orbit, over the study area

var before_collection = collection.filterDate(before_start, before_end);
var after_collection  = collection.filterDate(after_start, after_end);

print('Before flood images:', before_collection.size(), before_collection);
print('After flood images:', after_collection.size(), after_collection);
// check that both periods contain at least one image

var before = before_collection.mosaic().clip(aoi);
var after  = after_collection.mosaic().clip(aoi);
// joins the scenes of each period into one image and cuts it to the study area

var smoothing_radius = 50;
var before_filtered = before.focal_mean(smoothing_radius, 'circle', 'meters');
var after_filtered  = after.focal_mean(smoothing_radius, 'circle', 'meters');
// reduces radar speckle (grainy noise) by averaging each pixel with its neighbours within 50 m


// ---------------------------- FLOOD EXTENT -----------------------------------

var difference = after_filtered.divide(before_filtered);
// ratio of after to before backscatter; water lowers backscatter, so flooded pixels change strongly

var flooded = difference.gt(difference_threshold).rename('flood');
// 1 = flooded, 0 = not flooded

var swater = ee.Image('JRC/GSW1_0/GlobalSurfaceWater').select('seasonality');
// number of months per year each pixel is covered by water (JRC Global Surface Water)
flooded = flooded.where(swater.gte(10), 0);
// removes permanent water bodies (water 10 or more months a year), e.g. lakes and rivers

flooded = flooded.updateMask(flooded);
// keeps only flooded pixels; all others become transparent (masked)

var connections = flooded.connectedPixelCount();
flooded = flooded.updateMask(connections.gte(8));
// removes isolated pixels: a flood pixel must be connected to at least 8 others

var slope = ee.Terrain.slope(ee.Image('WWF/HydroSHEDS/03VFDEM'));
flooded = flooded.updateMask(slope.lt(5));
// removes pixels on slopes of 5 degrees or more, where flood water cannot stay


// ---------------------------- DISPLAY ----------------------------------------

Map.centerObject(aoi, 9);
Map.addLayer(before_filtered, {min: -25, max: 0}, 'Before flood', false);
Map.addLayer(after_filtered, {min: -25, max: 0}, 'After flood', false);
Map.addLayer(difference, {min: 0, max: 2}, 'Difference', false);
Map.addLayer(flooded, {palette: '0000FF'}, 'Flooded areas');
// false = layer is loaded but switched off; tick it in the Layers panel to view


// ---------------------------- EXPORT -----------------------------------------

Export.image.toDrive({
  image: flooded,
  description: 'Flood_extent',
  folder: 'GEE_exports',
  fileNamePrefix: 'flood_extent',
  region: aoi.geometry(),
  scale: 10,
  maxPixels: 1e13
});
// saves the flood pixels as a GeoTIFF in Google Drive; start it from the Tasks tab (top right)

Export.image.toDrive({
  image: before_filtered,
  description: 'Before_flood',
  folder: 'GEE_exports',
  fileNamePrefix: 'before_flood',
  region: aoi.geometry(),
  scale: 10,
  maxPixels: 1e13
});

Export.image.toDrive({
  image: after_filtered,
  description: 'After_flood',
  folder: 'GEE_exports',
  fileNamePrefix: 'after_flood',
  region: aoi.geometry(),
  scale: 10,
  maxPixels: 1e13
});
// saves the speckle-filtered before and after flood SAR images as GeoTIFFs

var flooded_vec = flooded.reduceToVectors({
  scale: 10,
  geometryType: 'polygon',
  geometry: aoi,
  eightConnected: false,
  bestEffort: true,
  tileScale: 2
});
// converts the flood pixels into polygons
// bestEffort = true lets GEE use a coarser scale if the area is too large; tileScale = 2 reduces memory errors

Export.table.toDrive({
  collection: flooded_vec,
  description: 'Flood_extent_vector',
  folder: 'GEE_exports',
  fileFormat: 'SHP',
  fileNamePrefix: 'flood_extent_vector'
});
// saves the flood polygons as a shapefile in Google Drive (for ArcGIS / QGIS)
