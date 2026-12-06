// Copy this file to tile_config.js (same folder). tile_config.js is gitignored: never commit a key.
//
// Option 1 - CARTO basemaps (default). Get a free API key at https://carto.com/ (basemaps dashboard);
// terms: https://carto.com/legal/basemap-terms/ . Attribution is added automatically.
window.TILE_CONFIG = {
  provider: 'carto',
  key: 'PASTE_YOUR_CARTO_KEY_HERE',
  style: 'rastertiles/voyager'   // or 'light_all', 'dark_all'
};
//
// Option 2 - any other raster service you are allowed to use (read its usage policy first):
// window.TILE_CONFIG = {
//   provider: 'custom',
//   url: 'https://YOUR-TILE-HOST/{z}/{x}/{y}.png?key=YOUR_KEY',
//   attribution: '&copy; OpenStreetMap contributors &copy; YOUR PROVIDER',
//   maxZoom: 19
// };
