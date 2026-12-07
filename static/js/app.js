// EcoRoute AI - map, search, route cards, step list and navigation.
(() => {
  const G = Guidance;
  const $ = id => document.getElementById(id);
  // route colours come from the theme (css/theme.css), so they follow light / dark
  const cssVar = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const route = (label, key) => ({ label, base: label, key, get color() { return cssVar(`--route-${this.key}`); } });
  // the server names each route for this trip (e.g. "Fastest · Eco" when the fastest also burns the least fuel).
  // Green always marks the route that really is the eco choice, so in that case Fastest turns green and the
  // "Second Best" route takes the blue.
  const applyLabels = routes => {
    for (const k in ROUTES) { ROUTES[k].label = ROUTES[k].base; ROUTES[k].key = k; }
    for (const r of routes) if (ROUTES[r.id] && r.label) ROUTES[r.id].label = r.label;
    if (ROUTES.fastest.label.includes('Eco')) { ROUTES.fastest.key = 'eco'; ROUTES.eco.key = 'fastest'; }
  };
  const ROUTES = { fastest: route('Fastest', 'fastest'), eco: route('Eco', 'eco'), balanced: route('Balanced', 'balanced') };
  const STYLES = { light: 'https://tiles.openfreemap.org/styles/liberty', dark: 'https://tiles.openfreemap.org/styles/dark' };
  const isDark = () => document.documentElement.dataset.theme === 'dark';
  const CENTER = [77.5946, 12.9716];
  const RASTER_STYLE = { version: 8, sources: { osm: { type: 'raster', tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'], tileSize: 256, maxzoom: 19, attribution: '© OpenStreetMap contributors' } }, layers: [{ id: 'osm', type: 'raster', source: 'osm' }] };
  const empty = () => ({ type: 'FeatureCollection', features: [] });
  // speed as a share of free-flow speed -> colour (dark red = jammed, green = free flow)
  const FLOW_STOPS = [[0.3, '#7b1113'], [0.5, '#d93025'], [0.65, '#f26b1d'], [0.8, '#f9ab00'], [0.9, '#9ccc3c'], [1.0, '#1e9e5a']];
  const HEAT_RAMP = [[0, 'rgba(249,171,0,0)'], [0.15, '#fde293'], [0.4, '#f9ab00'], [0.7, '#d93025'], [1, '#7b1113']];
  const flowExpr = prop => ['interpolate', ['linear'], ['get', prop], ...FLOW_STOPS.flat()];
  function flowColor(r) {
    const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
    if (r <= FLOW_STOPS[0][0]) return FLOW_STOPS[0][1];
    for (let i = 1; i < FLOW_STOPS.length; i++) {
      const [r1, c1] = FLOW_STOPS[i];
      if (r <= r1) {
        const [r0, c0] = FLOW_STOPS[i - 1], t = (r - r0) / (r1 - r0), a = hex(c0), b = hex(c1);
        return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * t)).join(',')})`;
      }
    }
    return FLOW_STOPS[FLOW_STOPS.length - 1][1];
  }
  const GRADES = { light: { A: '#137333', B: '#5f9e2f', C: '#b06000', D: '#c5221f', E: '#7b1113' },
                   dark: { A: '#81c995', B: '#a8c66c', C: '#fcc934', D: '#f28b82', E: '#ee675c' } };
  const GRADE_COLOR = new Proxy({}, { get: (_, g) => GRADES[isDark() ? 'dark' : 'light'][g] });

  const state = { from: null, to: null, vehicle: 'small', routes: [], selected: 'fastest', result: null, traffic: false, trafficMode: 'lines', satellite: false, ready: false, request: 0 };
  let nav = null, bubbles = [], markers = {}, placeMarker = null, popup = null, picked = null;

  // ------------------------------------------------------------------ map
  const map = new maplibregl.Map({ container: 'map', style: STYLES[isDark() ? 'dark' : 'light'], center: CENTER, zoom: 11.3, attributionControl: { compact: true } });
  map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'top-right');
  map.addControl(new maplibregl.GeolocateControl({ positionOptions: { enableHighAccuracy: true }, trackUserLocation: true }), 'top-right');
  map.addControl(new maplibregl.ScaleControl(), 'bottom-right');
  let styleLoaded = false, fellBack = false;
  const fallback = () => { if (!styleLoaded && !fellBack) { fellBack = true; map.setStyle(RASTER_STYLE); map.once('idle', () => { setupLayers(); themeMap(); }); } };
  map.on('error', e => { if (!styleLoaded && /openfreemap/.test(String(e.error && (e.error.url || e.error.message)))) fallback(); });
  setTimeout(fallback, 9000);
  map.on('load', setupLayers);
  // the hosted style names a few icons its sprite lacks: give them an invisible placeholder
  map.on('styleimagemissing', e => { if (!map.hasImage(e.id)) map.addImage(e.id, { width: 1, height: 1, data: new Uint8Array(4) }); });

  function setupLayers() {
    if (state.ready) return;
    styleLoaded = true; state.ready = true;
    map.addSource('sat', { type: 'raster', tileSize: 256, maxzoom: 18, attribution: 'Imagery © Esri, Maxar, Earthstar Geographics', tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'] });
    map.addLayer({ id: 'sat', type: 'raster', source: 'sat', layout: { visibility: 'none' } });
    map.addSource('traffic', { type: 'geojson', data: empty() });
    const round = { 'line-cap': 'round', 'line-join': 'round' };
    // Roads view: colour follows the speed ratio continuously, and slower roads are drawn thicker so jams stand out
    const jamWidth = (a, b) => ['interpolate', ['linear'], ['zoom'], 10, ['*', a, ['-', 1.8, ['get', 'ratio']]], 16, ['*', b, ['-', 1.8, ['get', 'ratio']]]];
    map.addLayer({ id: 'traffic-casing', type: 'line', source: 'traffic', layout: round, filter: ['<', ['get', 'ratio'], 0.65], paint: { 'line-color': casing(), 'line-opacity': 0.8, 'line-width': jamWidth(2.4, 8) } });
    map.addLayer({ id: 'traffic', type: 'line', source: 'traffic', layout: round, paint: { 'line-color': flowExpr('ratio'), 'line-width': jamWidth(1.4, 5) } });
    // Heatmap view: where the congested road-kilometres are, aggregated on a grid
    map.addLayer({ id: 'traffic-heat', type: 'heatmap', source: 'traffic', layout: { visibility: 'none' }, paint: {
      'heatmap-weight': ['get', 'w'], 'heatmap-intensity': ['interpolate', ['linear'], ['zoom'], 10, 0.5, 16, 1.0],
      'heatmap-radius': ['interpolate', ['exponential', 1.6], ['zoom'], 9, 10, 12, 22, 16, 60],
      'heatmap-color': ['interpolate', ['linear'], ['heatmap-density'], ...HEAT_RAMP.flat()], 'heatmap-opacity': 0.75 } });
    for (const id of ['alt', 'sel', 'slow', 'done']) map.addSource(`route-${id}`, { type: 'geojson', data: empty() });
    const width = (a, b) => ['interpolate', ['linear'], ['zoom'], 10, a, 17, b];
    map.addLayer({ id: 'alt-casing', type: 'line', source: 'route-alt', layout: round, paint: { 'line-color': casing(), 'line-width': width(7, 13) } });
    map.addLayer({ id: 'alt', type: 'line', source: 'route-alt', layout: round, paint: { 'line-color': ['get', 'color'], 'line-opacity': 0.55, 'line-width': width(4.5, 9) } });
    map.addLayer({ id: 'sel-casing', type: 'line', source: 'route-sel', layout: round, paint: { 'line-color': '#0b2f66', 'line-width': width(9, 17) } });
    map.addLayer({ id: 'sel', type: 'line', source: 'route-sel', layout: round, paint: { 'line-color': ['get', 'color'], 'line-width': width(6, 12) } });
    map.addLayer({ id: 'slow', type: 'line', source: 'route-slow', layout: round, paint: { 'line-color': flowExpr('ratio'), 'line-width': width(4, 8) } });
    map.addLayer({ id: 'done', type: 'line', source: 'route-done', layout: round, paint: { 'line-color': isDark() ? '#5f6368' : '#9aa0a6', 'line-width': width(6, 12) } });
    map.on('click', 'alt', e => select(e.features[0].properties.id));
    map.on('mouseenter', 'alt', () => map.getCanvas().style.cursor = 'pointer');
    map.on('mouseleave', 'alt', () => map.getCanvas().style.cursor = '');
    drawRoutes(); updateTraffic();
    openFromUrl();
  }

  // ------------------------------------------------------------------ theme
  const casing = () => isDark() ? '#202124' : '#fff';
  const OWN = new Set(['sat', 'traffic', 'traffic-casing', 'traffic-heat', 'alt-casing', 'alt', 'sel-casing', 'sel', 'slow', 'done']);
  function themeMap() {                                   // paint that depends on the theme
    if (!state.ready) return;
    map.setPaintProperty('alt-casing', 'line-color', casing());
    map.setPaintProperty('traffic-casing', 'line-color', casing());
    map.setPaintProperty('done', 'line-color', isDark() ? '#5f6368' : '#9aa0a6');
    if (fellBack && map.getLayer('osm')) {                // raster fallback has no dark style: dim the tiles
      map.setPaintProperty('osm', 'raster-brightness-max', isDark() ? 0.42 : 1);
      map.setPaintProperty('osm', 'raster-saturation', isDark() ? -0.6 : 0);
    }
  }
  function setTheme(theme, save) {
    document.documentElement.dataset.theme = theme;
    if (save) { try { localStorage.setItem('ecoroute-theme', theme); } catch {} }
    $('btnTheme').textContent = theme === 'dark' ? 'Light' : 'Dark';
    $('btnTheme').setAttribute('aria-pressed', theme === 'dark');
    if (!state.ready) return;
    if (!fellBack) {
      // swap the base map but carry over this app's own sources and layers (routes, traffic, satellite)
      map.setStyle(STYLES[theme], { transformStyle: (prev, next) => {
        if (!prev) return next;
        const sources = { ...next.sources };
        for (const [id, src] of Object.entries(prev.sources)) if (id === 'sat' || id === 'traffic' || id.startsWith('route-')) sources[id] = src;
        const themed = { 'alt-casing': casing(), 'traffic-casing': casing(), done: isDark() ? '#5f6368' : '#9aa0a6' };
        const own = prev.layers.filter(l => OWN.has(l.id)).map(l => themed[l.id] ? { ...l, paint: { ...l.paint, 'line-color': themed[l.id] } } : l);
        return { ...next, sources, layers: [...next.layers, ...own] };
      } });
      map.once('style.load', () => { themeMap(); drawRoutes(); });
    } else themeMap();
    drawRoutes();
    if (state.result) renderRoutes();
    if (!$('modal').hidden && state.result && $('modalTitle').textContent.startsWith('Trip insights')) {
      const on = document.querySelector('.ins-tabs button.on'), tabs = { 'Best time to leave': 'time', 'Other ways to travel': 'modes' };
      openInsights(tabs[on && on.textContent] || 'meaning');
    }
  }
  $('btnTheme').onclick = () => setTheme(isDark() ? 'light' : 'dark', true);
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', e => {
    let saved = null; try { saved = localStorage.getItem('ecoroute-theme'); } catch {}
    if (!saved) setTheme(e.matches ? 'dark' : 'light', false);
  });
  $('btnTheme').textContent = isDark() ? 'Light' : 'Dark'; $('btnTheme').setAttribute('aria-pressed', isDark());

  const line = (coords, props) => ({ type: 'Feature', properties: props, geometry: { type: 'LineString', coordinates: coords } });
  const setData = (id, features) => map.getSource(id) && map.getSource(id).setData({ type: 'FeatureCollection', features });

  function drawRoutes() {
    if (!state.ready) return;
    const sel = state.routes.find(r => r.id === state.selected);
    const others = state.routes.filter(r => r !== sel);
    setData('route-alt', nav ? [] : others.map(r => line(r.coords, { id: r.id, color: ROUTES[r.id].color })));
    setData('route-sel', sel ? [line(sel.coords, { color: ROUTES[sel.id].color })] : []);
    setData('route-slow', sel ? sel.traffic.filter(t => (t[3] ?? 1) < 0.85).map(([a, b, level, ratio]) => line(sel.coords.slice(a, b + 1), { level, ratio: ratio ?? 0.5 })) : []);
    setData('route-done', []);
    drawBubbles();
  }

  // each label sits where its route is farthest from the other routes
  function drawBubbles() {
    bubbles.forEach(b => b.remove()); bubbles = [];
    if (nav || !state.routes.length) return;
    const taken = [];
    for (const r of state.routes) {
      const others = state.routes.filter(o => o !== r).flatMap(o => o.coords.filter((_, i) => i % 3 === 0));
      const path = G.prepare(r);
      let best = G.locate(path, path.total / 2).point, score = -1;
      for (let f = 0.2; f <= 0.8; f += 0.025) {                       // by distance, not by point count
        const p = G.locate(path, path.total * f).point;
        const apart = others.length ? Math.min(...others.map(q => G.distance(p, q))) : 0;
        const spaced = taken.length ? Math.min(...taken.map(q => G.distance(p, q))) : 1e9;
        const s = Math.min(apart, 600) + Math.min(spaced, path.total * 0.2) - Math.abs(f - 0.5) * 100;
        if (s > score) { score = s; best = p; }
      }
      taken.push(best);
      const el = document.createElement('button');
      el.className = `bubble${r.id === state.selected ? ' on' : ''}`;
      el.style.setProperty('--c', ROUTES[r.id].color);
      el.innerHTML = `${G.fmtDuration(r.duration_s)}<small>${ROUTES[r.id].label} · ${G.fmtDistance(r.distance_m)}</small>`;
      el.addEventListener('click', e => { e.stopPropagation(); select(r.id); });
      bubbles.push(new maplibregl.Marker({ element: el, anchor: 'bottom' }).setLngLat(best).addTo(map));
    }
  }

  function fitRoutes() {
    if (!state.routes.length) return;
    const b = new maplibregl.LngLatBounds();
    state.routes.forEach(r => r.coords.forEach(c => b.extend(c)));
    const wide = window.innerWidth > 720;
    const padding = wide ? { top: 90, bottom: 60, left: 450, right: 80 } : { top: Math.round(window.innerHeight * 0.64), bottom: 40, left: 30, right: 30 };
    map.fitBounds(b, { padding, duration: 700, maxZoom: 16 });
  }

  // ------------------------------------------------------------------ traffic and satellite
  let trafficSeq = 0;
  async function updateTraffic() {
    $('btnTraffic').classList.toggle('on', state.traffic);
    $('legend').hidden = !state.traffic || !!nav;
    const heat = state.trafficMode === 'heat';
    $('legendRamp').style.background = heat
      ? `linear-gradient(90deg, ${HEAT_RAMP.slice(1).map(([t, c]) => `${c} ${Math.round(t * 100)}%`).join(', ')})`
      : `linear-gradient(90deg, ${FLOW_STOPS.map(([r, c]) => `${c} ${Math.round((r - 0.3) / 0.7 * 100)}%`).join(', ')})`;
    $('legendLow').textContent = heat ? 'Few jams' : 'Jammed (≤30% of free-flow speed)';
    $('legendHigh').textContent = heat ? 'Many congested km' : 'Free flow';
    if (!state.ready) return;
    map.setLayoutProperty('traffic', 'visibility', heat ? 'none' : 'visible');
    map.setLayoutProperty('traffic-casing', 'visibility', heat ? 'none' : 'visible');
    map.setLayoutProperty('traffic-heat', 'visibility', heat ? 'visible' : 'none');
    if (!state.traffic) { $('trafficSummary').textContent = ''; return setData('traffic', []); }
    const seq = ++trafficSeq;
    const b = map.getBounds();
    const q = new URLSearchParams({ bbox: [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()].map(v => v.toFixed(4)).join(','), departure: departure(), mode: state.trafficMode });
    try {
      const data = await api(`/api/traffic?${q}`);
      if (!state.traffic || seq !== trafficSeq) return;
      const top = data.max_jam_km || 1;
      setData('traffic', heat ? data.features.map(f => ({ ...f, properties: { ...f.properties, w: Math.min(1, f.properties.jam_km / top) } })) : data.features);
      const sm = data.summary;
      $('trafficSummary').textContent = sm ? `In view: traffic moves at ${Math.round(sm.speed_ratio * 100)}% of free-flow speed on average · ${sm.km_heavy} of ${sm.km} km slow or jammed · ${clock(sm.departure)}` : '';
      if (data.message) toast(data.message);
    } catch (e) { toast(e.message); }
  }
  document.querySelectorAll('#legend .seg button').forEach(b => b.onclick = () => {
    state.trafficMode = b.dataset.mode;
    document.querySelectorAll('#legend .seg button').forEach(o => { o.classList.toggle('on', o === b); o.setAttribute('aria-checked', o === b); });
    updateTraffic();
  });
  let trafficTimer;
  map.on('moveend', () => { if (state.traffic && !nav) { clearTimeout(trafficTimer); trafficTimer = setTimeout(updateTraffic, 350); } });
  $('btnTraffic').onclick = () => { state.traffic = !state.traffic; updateTraffic(); };
  $('btnSatellite').onclick = () => {
    state.satellite = !state.satellite;
    $('btnSatellite').classList.toggle('on', state.satellite);
    if (state.ready) map.setLayoutProperty('sat', 'visibility', state.satellite ? 'visible' : 'none');
  };

  // ------------------------------------------------------------------ helpers
  async function api(url) {
    let res;
    try { res = await fetch(url); } catch { throw new Error('Cannot reach the EcoRoute server. Is "python app.py" still running?'); }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `Request failed (${res.status})`);
    return body;
  }
  let toastTimer;
  function toast(text) { const t = $('toast'); t.textContent = text; t.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => t.hidden = true, 3500); }
  const departure = () => $('whenMode').value === 'at' && $('whenAt').value ? $('whenAt').value : '';
  const latlon = p => `${p.lat.toFixed(6)},${p.lon.toFixed(6)}`;
  async function named(lon, lat) {
    try { return await api(`/api/reverse?at=${lat},${lon}`); } catch { return { name: `${lat.toFixed(5)}, ${lon.toFixed(5)}`, lon, lat }; }
  }

  // ------------------------------------------------------------------ origin / destination
  function setEnd(which, place, plan = true) {
    state[which] = place;
    $(which).value = place ? place.name : '';
    if (markers[which]) { markers[which].remove(); delete markers[which]; }
    if (place) {
      let m;
      if (which === 'from') { const el = document.createElement('div'); el.className = 'pin-a'; m = new maplibregl.Marker({ element: el, draggable: true }); }
      else m = new maplibregl.Marker({ color: '#d93025', draggable: true });
      m.setLngLat([place.lon, place.lat]).addTo(map);
      m.on('dragend', async () => { const p = m.getLngLat(); setEnd(which, await named(p.lng, p.lat)); });
      markers[which] = m;
    }
    if (plan) planRoutes();
  }
  function showDirections() {
    $('searchCard').hidden = true; $('placeCard').hidden = true; $('details').hidden = true; $('directions').hidden = false;
    if (placeMarker) { placeMarker.remove(); placeMarker = null; }
  }
  function closeDirections() {
    state.routes = []; state.result = null; state.request++;
    setEnd('from', null, false); setEnd('to', null, false);
    $('routes').innerHTML = ''; $('notice').hidden = true; $('loading').hidden = true; $('dataNote').hidden = true; $('insights').hidden = true;
    $('directions').hidden = true; $('searchCard').hidden = false; $('searchInput').value = '';
    drawRoutes(); history.replaceState(null, '', location.pathname);
  }

  async function planRoutes() {
    const id = ++state.request;
    state.routes = []; state.result = null; state.profile = null; $('routes').innerHTML = ''; $('dataNote').hidden = true; $('notice').hidden = true; $('insights').hidden = true; drawRoutes();
    if (!state.from || !state.to) { $('loading').hidden = true; return; }
    $('loading').hidden = false;
    const q = new URLSearchParams({ from: latlon(state.from), to: latlon(state.to), vehicle: state.vehicle, departure: departure() });
    try {
      const data = await api(`/api/route?${q}`);
      if (id !== state.request) return;
      state.result = data; state.routes = data.routes; applyLabels(state.routes);
      if (!state.routes.some(r => r.id === state.selected)) state.selected = 'fastest';
      renderRoutes(); drawRoutes(); fitRoutes();
      history.replaceState(null, '', `?${q}`);
    } catch (e) {
      if (id !== state.request) return;
      notice(e.message, true);
    } finally { if (id === state.request) $('loading').hidden = true; }
  }
  function notice(text, error) { const n = $('notice'); n.textContent = text; n.classList.toggle('error', !!error); n.hidden = !text; }

  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  const clock = iso => new Date(iso).toLocaleTimeString('en-IN', { hour: 'numeric', minute: '2-digit', timeZone: 'Asia/Kolkata' });

  function renderRoutes() {
    const box = $('routes'); box.innerHTML = '';
    const d = state.result;
    notice([d.message, d.origin.snap_m > 150 ? `Start moved ${d.origin.snap_m} m to the nearest road.` : '', d.destination.snap_m > 150 ? `Destination moved ${d.destination.snap_m} m to the nearest road.` : ''].filter(Boolean).join(' '));
    for (const r of state.routes) {
      const card = el('div', `route${r.id === state.selected ? ' on' : ''}`);
      card.dataset.id = r.id; card.tabIndex = 0; card.style.setProperty('--c', ROUTES[r.id].color);
      const top = el('div', 'top'); const left = el('div');
      left.append(el('span', 'time', G.fmtDuration(r.duration_s)), el('span', 'dist', `  (${G.fmtDistance(r.distance_m)})`));
      const tags = el('div', 'tags');
      if (r.sustainability) {
        const sc = r.sustainability, chip = el('button', 'score');
        chip.style.setProperty('--g', GRADE_COLOR[sc.grade]);
        chip.title = 'Sustainability score: how is it calculated?';
        chip.innerHTML = `<b>${sc.score}</b><span>${sc.grade}</span>`;
        chip.onclick = e => { e.stopPropagation(); showScore(r.id); };
        tags.append(chip);
      }
      tags.append(el('span', 'badge', ROUTES[r.id].label));
      top.append(left, tags);
      const facts = el('div', 'facts');
      const fact = (k, v) => { const s = el('span', '', `${k} `); s.append(el('b', '', v)); facts.append(s); };
      fact('Arrive', clock(r.arrival)); fact('Fuel', `${r.fuel_l.toFixed(2)} L`); fact('CO₂', `${r.co2_kg.toFixed(2)} kg`);
      fact('Signals', String(r.signals)); fact('Traffic delay', r.delay_s < 60 ? 'under 1 min' : G.fmtDuration(r.delay_s)); fact('Emission exposure', `${r.exposure.toFixed(0)}/100`);
      const buttons = el('div', 'row');
      const start = el('button', 'pill primary', '▲ Start'); start.onclick = e => { e.stopPropagation(); startNav(); };
      const steps = el('button', 'pill', 'Steps'); steps.onclick = e => { e.stopPropagation(); showDetails(); };
      const why = el('button', 'pill', 'Score breakdown'); why.onclick = e => { e.stopPropagation(); showScore(r.id); };
      buttons.append(start, steps, why);
      const impact = el('button', 'impact');
      if (r.impact) {
        impact.textContent = `🌳 ${r.co2_kg.toFixed(2)} kg CO₂ ≈ what a tree absorbs in ${Math.round(r.impact.tree_days)} days · as a daily commute, ${r.impact.commute_year_trees} trees a year`;
        impact.onclick = e => { e.stopPropagation(); select(r.id); openInsights('meaning'); };
      }
      card.append(top, el('div', 'via', r.via ? `via ${r.via}` : 'via local roads'), facts, trafficStrip(r), el('div', 'note', r.note), impact, buttons);
      card.onclick = () => select(r.id);
      card.onkeydown = e => { if (e.key === 'Enter') select(r.id); };
      box.append(card);
    }
    const t = d.traffic;
    $('dataNote').textContent = `Times use ${t.live_locations.length ? `live readings at ${t.live_locations.length} locations and ` : ''}traffic predicted by the model trained on collected TomTom data. Fuel and CO₂ are estimates for ${d.vehicle.label.toLowerCase()} (${d.vehicle.note}).`;
    $('insights').hidden = false;
    const link = el('button', 'link inline', 'View the datasets used'); link.onclick = showDatasets;
    $('dataNote').append(' ', link);
    $('dataNote').hidden = false;
  }

  // congestion along the route, drawn by distance: one coloured block per stretch
  function trafficStrip(r) {
    const box = el('div', 'strip-box');
    const prof = r.congestion_profile || [];
    if (!prof.length) return box;
    const bar = el('div', 'strip'); bar.setAttribute('role', 'img');
    const slow = prof.filter(p => p[2] < 0.65).reduce((a, p) => a + p[1] - p[0], 0);
    bar.setAttribute('aria-label', `Traffic along the route: ${Math.round(slow * 100)}% of the distance is slow or jammed`);
    for (const [a, b, ratio] of prof) {
      const seg = el('i'); seg.style.left = `${a * 100}%`; seg.style.width = `${Math.max((b - a) * 100, 0.4)}%`;
      seg.style.background = flowColor(ratio); seg.title = `${Math.round(ratio * 100)}% of free-flow speed`;
      bar.append(seg);
    }
    const cap = el('div', 'strip-cap');
    cap.append(el('span', '', 'Start'), el('span', '', `Traffic: avg ${Math.round((r.speed_ratio ?? 1) * 100)}% of free-flow speed · ${Math.round(slow * 100)}% of the way slow`), el('span', '', 'End'));
    box.append(bar, cap);
    return box;
  }
  function select(id) {
    if (nav || state.selected === id) return;
    state.selected = id;
    document.querySelectorAll('.route').forEach(c => c.classList.toggle('on', c.dataset.id === id));
    drawRoutes();
    if (!$('details').hidden) showDetails();
  }
  const selectedRoute = () => state.routes.find(r => r.id === state.selected);

  // ------------------------------------------------------------------ dialogs
  let modalBack = null, lastFocus = null;
  function openModal(title, body, back) {
    if ($('modal').hidden) lastFocus = document.activeElement;
    Insights.hideTip(); $('modalTitle').textContent = title; $('modalBody').replaceChildren(body); $('modalBody').scrollTop = 0;
    modalBack = back || null; $('modalBack').hidden = !back;
    $('modal').hidden = false; $('modalClose').focus();
  }
  function closeModal() { Insights.hideTip(); $('modal').hidden = true; if (lastFocus && lastFocus.focus) lastFocus.focus(); }
  $('modalClose').onclick = closeModal;
  $('modalBack').onclick = () => modalBack && modalBack();
  $('modal').addEventListener('click', e => { if (e.target === $('modal')) closeModal(); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('modal').hidden) closeModal(); });
  const fmtNum = v => v === null || v === undefined ? '' : typeof v === 'number' ? (Number.isInteger(v) ? v.toLocaleString('en-IN') : v.toLocaleString('en-IN', { maximumFractionDigits: 4 })) : String(v);
  const fmtBytes = b => b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : b >= 1e3 ? `${(b / 1e3).toFixed(0)} KB` : `${b} B`;

  // sustainability score: the total, every part with its value, points and rule, and the other routes for comparison
  function showScore(id) {
    const r = state.routes.find(x => x.id === id); if (!r || !r.sustainability) return;
    const sc = r.sustainability, box = el('div', 'score-view');
    const head = el('div', 'score-head');
    const ring = el('div', 'ring'); ring.style.setProperty('--g', GRADE_COLOR[sc.grade]); ring.style.setProperty('--p', sc.score);
    ring.innerHTML = `<b>${sc.score}</b><small>/100</small>`;
    const txt = el('div');
    txt.append(el('div', 'grade', `Grade ${sc.grade} · ${sc.label}`),
      el('div', 'muted', `${ROUTES[r.id].label} route · ${G.fmtDistance(r.distance_m)} · ${G.fmtDuration(r.duration_s)} · ${state.result.vehicle.label}`));
    head.append(ring, txt);
    box.append(head, el('h3', '', 'How the score is made'),
      el('p', 'muted', 'Five parts are added up. Each part gives points on a straight line between a best value (all points) and a worst value (no points).'));
    const table = el('div', 'parts');
    for (const p of sc.parts) {
      const row = el('div', 'part');
      const t = el('div', 'part-top');
      t.append(el('b', '', p.label), el('span', 'pts', `${p.points.toFixed(1)} / ${p.max}`));
      const bar = el('div', 'bar'); const fill = el('i'); fill.style.width = `${p.points / p.max * 100}%`; bar.append(fill);
      const val = el('div', 'part-val');
      val.append(el('span', '', 'This route: '), el('b', '', `${fmtNum(p.value)} ${p.unit}`), el('span', 'muted', `  (best ${fmtNum(p.best)}, worst ${fmtNum(p.worst)})`));
      row.append(t, bar, val, el('div', 'how', p.how));
      table.append(row);
    }
    const sum = el('div', 'part total');
    sum.append(el('b', '', 'Total'), el('b', '', `${sc.parts.map(p => p.points.toFixed(1)).join(' + ')} = ${sc.score}`));
    table.append(sum);
    box.append(table);
    if (state.routes.length > 1) {
      box.append(el('h3', '', 'Compared with the other routes'));
      const cmp = el('div', 'cmp');
      for (const o of [...state.routes].sort((a, b) => b.sustainability.score - a.sustainability.score)) {
        const c = el('button', `cmp-row${o.id === r.id ? ' on' : ''}`); c.style.setProperty('--c', ROUTES[o.id].color);
        const b = el('div', 'bar'); const f = el('i'); f.style.width = `${o.sustainability.score}%`; f.style.background = GRADE_COLOR[o.sustainability.grade]; b.append(f);
        c.append(el('span', 'name', ROUTES[o.id].label), b, el('b', '', `${o.sustainability.score} ${o.sustainability.grade}`),
          el('span', 'muted', `${o.co2_kg.toFixed(2)} kg CO₂`));
        c.onclick = () => { select(o.id); showScore(o.id); };
        cmp.append(c);
      }
      box.append(cmp);
    }
    box.append(el('p', 'muted small', 'Grades: A 80+, B 65+, C 50+, D 35+, E below 35. Benchmarks are this project’s assumptions, not an official standard; fuel and CO₂ are model estimates for the chosen vehicle.'));
    const ds = el('button', 'pill', 'View the datasets behind these numbers'); ds.onclick = () => showDatasets(() => showScore(id));
    box.append(ds);
    openModal('Sustainability score', box);
  }

  // datasets: provenance cards, then a paged table of a dataset's rows
  let datasetCache = null;
  async function showDatasets(back) {
    const box = el('div'); box.append(el('div', 'loading', 'Loading datasets…'));
    const backFn = typeof back === 'function' ? back : null;
    openModal('Datasets used', box, backFn);
    try { datasetCache = datasetCache || (await api('/api/datasets')).datasets; } catch (e) { box.replaceChildren(el('div', 'notice error', e.message)); return; }
    box.replaceChildren(el('p', 'muted', 'Everything EcoRoute AI computes comes from these datasets. Open one to see its source, licence and rows.'));
    const list = el('div', 'ds-list');
    for (const d of datasetCache) {
      const c = el('button', 'ds-card');
      const top = el('div', 'ds-top');
      top.append(el('b', '', d.title), el('span', `tag ${d.used_in_routing ? 'used' : 'unused'}`, d.used_in_routing ? 'Used in routing' : 'Not used in routing'));
      const meta = [d.rows !== null ? `${fmtNum(d.rows)} rows` : '', ...d.raw_files.filter(f => f.bytes).map(f => `raw ${fmtBytes(f.bytes)}`)].filter(Boolean).join(' · ');
      c.append(top, el('div', 'ds-role', d.role), el('div', 'muted small', meta));
      c.onclick = () => showDataset(d, 0, backFn);
      list.append(c);
    }
    box.append(list);
  }
  async function showDataset(d, offset, outerBack) {
    const box = el('div', 'ds-view');
    const info = el('dl', 'ds-info');
    const add = (k, v, url) => { if (!v) return; info.append(el('dt', '', k)); const dd = el('dd'); if (url) { const a = el('a', '', v); a.href = url; a.target = '_blank'; a.rel = 'noopener'; dd.append(a); } else dd.textContent = v; info.append(dd); };
    add('How the app uses it', d.role); add('Source', d.source); add('Link', d.url, d.url); add('Licence', d.license); add('Coverage', d.coverage);
    add('Raw files', d.raw_files.map(f => `${f.path}${f.bytes ? ` (${fmtBytes(f.bytes)})` : ''}`).join(', '));
    add('Shown below', d.preview_file); add('Quality notes', d.quality);
    if (d.catalog_ids.length) add('Catalogue', `docs/datasets/DATASET_CATALOG.csv: ${d.catalog_ids.join(', ')}`);
    box.append(info);
    const tableBox = el('div', 'loading', 'Loading rows…'); box.append(tableBox);
    openModal(d.title, box, () => showDatasets(outerBack));
    let data;
    try { data = await api(`/api/datasets/${encodeURIComponent(d.id)}?offset=${offset}&limit=50`); } catch (e) { tableBox.className = 'notice error'; tableBox.textContent = e.message; return; }
    if (data.message) { tableBox.className = 'notice'; tableBox.textContent = data.message; return; }
    const pager = el('div', 'pager');
    const first = data.offset + 1, last = data.offset + data.rows.length;
    const prev = el('button', 'pill', '‹ Previous'); prev.disabled = data.offset === 0; prev.onclick = () => showDataset(d, Math.max(0, data.offset - 50), outerBack);
    const next = el('button', 'pill', 'Next ›'); next.disabled = last >= data.total; next.onclick = () => showDataset(d, last, outerBack);
    const jump = el('button', 'pill', 'Random page'); jump.onclick = () => showDataset(d, Math.floor(Math.random() * Math.max(1, data.total - 50)), outerBack);
    pager.append(el('span', 'muted', `Rows ${fmtNum(first)}–${fmtNum(last)} of ${fmtNum(data.total)}`), prev, next, jump);
    const wrap = el('div', 'table-wrap'); const t = el('table'); const thead = el('thead'); const hr = el('tr');
    hr.append(el('th', '', '#')); data.columns.forEach(c => hr.append(el('th', '', c))); thead.append(hr);
    const tb = el('tbody');
    data.rows.forEach((row, i) => { const tr = el('tr'); tr.append(el('td', 'rn', fmtNum(data.offset + i + 1))); row.forEach(v => tr.append(el('td', typeof v === 'number' ? 'num' : '', fmtNum(v)))); tb.append(tr); });
    t.append(thead, tb); wrap.append(t);
    tableBox.replaceWith(pager, wrap);
  }
  $('btnDatasets').onclick = () => showDatasets();

  // trip insights: best time to leave, other ways to travel, what the CO2 means
  const tripQuery = () => new URLSearchParams({ from: latlon(state.from), to: latlon(state.to), vehicle: state.vehicle, departure: departure() });
  let passengers = 1;
  async function openInsights(tab) {
    const r = selectedRoute(); if (!r || !state.result) return;
    const box = el('div', 'ins');
    const tabs = el('div', 'ins-tabs'); tabs.setAttribute('role', 'tablist');
    const body = el('div', 'ins-body');
    const TABS = [['time', 'Best time to leave'], ['modes', 'Other ways to travel'], ['meaning', 'What the CO₂ means']];
    for (const [key, label] of TABS) {
      const b = el('button', key === tab ? 'on' : '', label); b.setAttribute('role', 'tab'); b.setAttribute('aria-selected', key === tab);
      b.onclick = () => openInsights(key); tabs.append(b);
    }
    box.append(tabs, body);
    openModal(`Trip insights · ${ROUTES[r.id].label} route`, box);
    if (tab === 'modes') {
      const pick = el('div', 'ins-pass'); pick.append(el('span', 'muted', 'People in the car: '));
      for (const n of [1, 2, 3, 4]) { const b = el('button', `pill${n === passengers ? ' on' : ''}`, String(n)); b.onclick = () => { passengers = n; openInsights('modes'); }; pick.append(b); }
      body.append(pick, Insights.modes(state.result.modes, passengers));
    } else if (tab === 'meaning') {
      body.append(Insights.meaning(r, state.result.modes, ROUTES));
    } else {
      body.append(el('div', 'loading', 'Working out every hour of the day…'));
      const key = tripQuery().toString();
      try {
        if (!state.profile || state.profile.key !== key) state.profile = { key, data: await api(`/api/departure-profile?${key}`) };
        if ($('modal').hidden || $('modalBody').firstChild !== box) return;
        body.replaceChildren(Insights.bestTime(state.profile.data, state.routes, ROUTES, r.id));
      } catch (e) { body.replaceChildren(el('div', 'notice error', e.message)); }
    }
  }
  document.querySelectorAll('.ins-btn[data-tab]').forEach(b => b.onclick = () => openInsights(b.dataset.tab));
  $('printReport').onclick = () => { const q = tripQuery(); q.set('route', state.selected); window.open(`/report?${q}`, '_blank'); };

  // ------------------------------------------------------------------ step list
  function showDetails() {
    const r = selectedRoute(); if (!r) return;
    $('directions').hidden = true; $('details').hidden = false;
    $('detailsTitle').textContent = `${G.fmtDuration(r.duration_s)} (${G.fmtDistance(r.distance_m)})`;
    $('detailsTitle').style.color = ROUTES[r.id].color;
    $('detailsSub').textContent = `${ROUTES[r.id].label} route via ${r.via || 'local roads'} · to ${state.to.name}`;
    const list = $('steps'); list.innerHTML = '';
    r.steps.forEach((s, i) => {
      const li = el('li'); li.tabIndex = 0;
      const ic = el('div'); ic.innerHTML = G.icon(s.type, s.modifier, '#3c4043');
      const what = el('div', 'what');
      const before = i ? r.steps[i - 1].distance_m : 0;
      what.append(el('div', '', i && before > 30 ? G.sentence(before, s) : s.text));
      if (s.distance_m > 0) what.append(el('div', 'len', `then continue ${G.fmtDistance(s.distance_m)} · ${G.fmtDuration(s.duration_s)}`));
      li.append(ic, what);
      li.onclick = () => map.easeTo({ center: [s.lon, s.lat], zoom: 17, duration: 600, padding: window.innerWidth > 720 ? { left: 420 } : { top: window.innerHeight * 0.6 } });
      list.append(li);
    });
  }
  $('backToRoutes').onclick = () => { $('details').hidden = true; $('directions').hidden = false; fitRoutes(); };
  $('startFromDetails').onclick = () => startNav();

  // ------------------------------------------------------------------ navigation
  function startNav() {
    const r = selectedRoute(); if (!r) return;
    const puckEl = el('div', 'puck');
    puckEl.innerHTML = '<svg viewBox="0 0 44 44"><circle cx="22" cy="22" r="20" fill="#fff"/><path d="M22 8 33 33 22 27 11 33Z" fill="#1a73e8"/></svg>';
    const puck = new maplibregl.Marker({ element: puckEl, rotationAlignment: 'map', pitchAlignment: 'map' }).setLngLat(r.coords[0]).addTo(map);
    nav = { path: G.prepare(r), s: 0, speed: 5, paused: false, voice: true, said: new Set(), follow: true, bearing: null, last: null, frame: 0, puck, gps: null, off: 0, done: false, drawn: -100 };
    $('panel').hidden = true; $('mapButtons').hidden = true; $('legend').hidden = true;
    $('navTop').hidden = false; $('navBottom').hidden = false; $('recenter').hidden = true;
    $('navPause').textContent = 'Pause'; $('navPause').hidden = false; $('navSpeed').textContent = '5×'; $('navSpeed').hidden = false; $('navGps').textContent = 'Use GPS'; $('navGps').classList.remove('on'); $('navVoice').textContent = '🔊';
    drawRoutes();
    speak(`Starting ${ROUTES[r.id].label} route. ${r.steps[0].text}`);
    updateNav(true);
    nav.frame = requestAnimationFrame(tick);
  }
  function stopNav() {
    if (!nav) return;
    cancelAnimationFrame(nav.frame); if (nav.gps !== null) navigator.geolocation.clearWatch(nav.gps);
    nav.puck.remove(); nav = null;
    if (window.speechSynthesis) speechSynthesis.cancel();
    $('navTop').hidden = true; $('navBottom').hidden = true; $('recenter').hidden = true;
    $('panel').hidden = false; $('mapButtons').hidden = false;
    map.jumpTo({ pitch: 0, bearing: 0, padding: { top: 0, bottom: 0, left: 0, right: 0 } });
    drawRoutes(); updateTraffic(); fitRoutes();
  }
  function tick(now) {
    if (!nav) return;
    const dt = nav.last === null ? 0 : Math.min(0.25, (now - nav.last) / 1000);
    nav.last = now;
    if (nav.gps === null && !nav.paused && !nav.done) {
      const g = G.guidance(nav.path, nav.s);
      const stretch = g.next.at - g.current.at;
      const metresPerSecond = stretch > 0 && g.current.duration_s > 0 ? stretch / g.current.duration_s : 8;
      nav.s = Math.min(nav.path.total, nav.s + Math.max(2, metresPerSecond) * nav.speed * dt);
      updateNav();
    }
    nav.frame = requestAnimationFrame(tick);
  }
  function updateNav(first) {
    const { path } = nav, pos = G.locate(path, nav.s), g = G.guidance(path, nav.s);
    nav.puck.setLngLat(pos.point).setRotation(pos.bearing);
    if (nav.bearing === null) nav.bearing = pos.bearing;
    nav.bearing += (((pos.bearing - nav.bearing + 540) % 360) - 180) * (first ? 1 : 0.12);
    if (nav.follow) map.jumpTo({ center: pos.point, zoom: 17, pitch: 55, bearing: nav.bearing, padding: { top: Math.round(window.innerHeight * 0.35), bottom: 0, left: 0, right: 0 } });
    if (Math.abs(nav.s - nav.drawn) > 8) { nav.drawn = nav.s; setData('route-done', [line([...path.coords.slice(0, pos.index + 1), pos.point], {})]); }
    const arrived = nav.s >= path.total - 12;
    const step = arrived ? path.steps[path.steps.length - 1] : g.next;
    $('navIcon').innerHTML = G.icon(step.type, step.modifier, '#fff');
    $('navDistance').textContent = arrived ? 'Arrived' : g.toNext > 30 ? `In ${G.fmtDistance(g.toNext)}` : 'Now';
    $('navText').textContent = step.text;
    $('navThen').hidden = arrived || !g.then;
    if (g.then) $('navThen').innerHTML = `Then ${G.icon(g.then.type, g.then.modifier, '#fff')}`;
    $('navMins').textContent = arrived ? 'You have arrived' : G.fmtDuration(g.seconds);
    $('navRest').textContent = `${G.fmtDistance(g.remaining)} · ${clock(new Date(Date.now() + (arrived ? 0 : g.seconds) * 1000))} · ${nav.gps === null ? 'simulated drive' : 'GPS'}`;
    if (arrived && !nav.done) { nav.done = true; speak(path.steps[path.steps.length - 1].text); $('navPause').hidden = true; }
    else if (!arrived) { const say = G.announcement(g, nav.said); if (say) speak(say); }
  }
  function speak(text) {
    if (!nav || !nav.voice || !window.speechSynthesis) return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text.replace(/\bkm\b/g, 'kilometres').replace(/(\d) m\b/g, '$1 metres'));
    u.lang = 'en-IN'; speechSynthesis.speak(u);
  }
  function useGps() {
    if (nav.gps !== null) {                                   // back to the simulation
      navigator.geolocation.clearWatch(nav.gps); nav.gps = null; nav.last = null;
      $('navGps').textContent = 'Use GPS'; $('navGps').classList.remove('on'); $('navPause').hidden = false; $('navSpeed').hidden = false; return updateNav();
    }
    if (!navigator.geolocation) return toast('This browser has no location support.');
    $('navGps').textContent = 'GPS on'; $('navGps').classList.add('on'); $('navPause').hidden = true; $('navSpeed').hidden = true;
    nav.gps = navigator.geolocation.watchPosition(async p => {
      if (!nav || nav.gps === null) return;
      const point = [p.coords.longitude, p.coords.latitude];
      const hit = G.project(nav.path, point, nav.s);
      const limit = Math.max(60, Math.min(p.coords.accuracy || 0, 150));
      if (hit.offset <= limit) { nav.off = 0; nav.s = hit.s; nav.done = false; return updateNav(); }
      nav.puck.setLngLat(point); if (nav.follow) map.easeTo({ center: point });
      if (++nav.off === 3) reroute(point);
    }, () => { toast('Location is not available. Continuing the simulated drive.'); if (nav && nav.gps !== null) useGps(); }, { enableHighAccuracy: true, maximumAge: 2000 });
  }
  async function reroute(point) {
    const session = nav;
    toast('Off route. Finding a new one…'); speak('Rerouting');
    try {
      const q = new URLSearchParams({ from: `${point[1]},${point[0]}`, to: latlon(state.to), vehicle: state.vehicle, departure: '' });
      const data = await api(`/api/route?${q}`);
      if (nav !== session) return;
      state.result = data; state.routes = data.routes; applyLabels(state.routes); if (!selectedRoute()) state.selected = 'fastest';
      renderRoutes(); nav.path = G.prepare(selectedRoute()); nav.s = 0; nav.said = new Set(); nav.off = 0; nav.drawn = -100; drawRoutes();
    } catch (e) { toast(e.message); if (nav === session) nav.off = 0; }
  }
  $('navExit').onclick = stopNav;
  $('navPause').onclick = () => { nav.paused = !nav.paused; nav.last = null; $('navPause').textContent = nav.paused ? 'Resume' : 'Pause'; };
  $('navSpeed').onclick = () => { nav.speed = { 1: 5, 5: 15, 15: 1 }[nav.speed]; $('navSpeed').textContent = `${nav.speed}×`; };
  $('navVoice').onclick = () => { nav.voice = !nav.voice; $('navVoice').textContent = nav.voice ? '🔊' : '🔇'; $('navVoice').setAttribute('aria-pressed', nav.voice); if (!nav.voice && window.speechSynthesis) speechSynthesis.cancel(); };
  $('navGps').onclick = useGps;
  $('recenter').onclick = () => { nav.follow = true; $('recenter').hidden = true; updateNav(true); };
  for (const ev of ['dragstart', 'rotatestart', 'zoomstart', 'pitchstart']) map.on(ev, e => { if (nav && e.originalEvent) { nav.follow = false; $('recenter').hidden = false; } });

  // ------------------------------------------------------------------ search suggestions
  const suggest = $('suggest');
  let suggestFor = null, items = [], active = -1, searchTimer, searchSeq = 0;
  function hideSuggest() { suggest.hidden = true; suggestFor = null; active = -1; searchSeq++; clearTimeout(searchTimer); }
  function openSuggest(input) {
    suggestFor = input; clearTimeout(searchTimer);
    const seq = ++searchSeq;
    searchTimer = setTimeout(async () => {
      const q = input.value.trim();
      let found = [];
      if (q.length >= 2) { try { found = (await api(`/api/search?q=${encodeURIComponent(q)}`)).results; } catch (e) { toast(e.message); } }
      if (seq !== searchSeq || document.activeElement !== input) return;
      items = found;
      if (input.id !== 'searchInput' && (!q || (state[input.id] && state[input.id].name === q))) items = [{ name: 'Your location', detail: 'Use this device’s position', here: true }, ...(q ? [] : found)];
      suggest.innerHTML = ''; active = -1;
      items.forEach(it => {
        const b = el('button'); b.type = 'button'; b.append(el('span', '', it.name), el('small', '', it.detail));
        b.addEventListener('mousedown', e => { e.preventDefault(); choose(it); });
        suggest.append(b);
      });
      if (!items.length && q.length >= 2) suggest.append(el('button', '', 'No matching place. You can click on the map instead.'));
      const box = input.getBoundingClientRect();
      Object.assign(suggest.style, { left: `${box.left}px`, top: `${box.bottom + 4}px`, width: `${box.width}px` });
      suggest.hidden = !suggest.children.length;
    }, 180);
  }
  async function choose(it) {
    const input = suggestFor; hideSuggest(); if (!input) return; input.blur();
    if (it.here) return locateMe(input.id);
    if (input.id === 'searchInput') showPlace(it, true); else setEnd(input.id, it);
  }
  for (const id of ['searchInput', 'from', 'to']) {
    const input = $(id);
    input.addEventListener('input', () => openSuggest(input));
    input.addEventListener('focus', () => { input.select(); openSuggest(input); });
    input.addEventListener('blur', () => { hideSuggest(); if (id !== 'searchInput') input.value = state[id] ? state[id].name : ''; });
    input.addEventListener('keydown', async e => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault(); if (!items.length) return;
        active = (active + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
        [...suggest.children].forEach((c, i) => c.classList.toggle('active', i === active));
      } else if (e.key === 'Enter') {
        e.preventDefault();
        suggestFor = input;
        if (active >= 0 && items[active]) return choose(items[active]);
        const q = input.value.trim(); if (!q) return;
        try { const r = (await api(`/api/search?q=${encodeURIComponent(q)}`)).results; if (r.length) { suggestFor = input; choose(r[0]); } else toast('No matching place found.'); } catch (err) { toast(err.message); }
      } else if (e.key === 'Escape') input.blur();
    });
  }
  function showPlace(p, move) {
    picked = p; $('placeName').textContent = p.name; $('placeDetail').textContent = p.detail || `${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}`;
    $('placeCard').hidden = false; $('searchInput').value = p.name;
    if (placeMarker) placeMarker.remove();
    placeMarker = new maplibregl.Marker({ color: '#d93025' }).setLngLat([p.lon, p.lat]).addTo(map);
    if (move) map.flyTo({ center: [p.lon, p.lat], zoom: 15, duration: 900 });
  }
  function locateMe(which) {
    if (!navigator.geolocation) return toast('This browser has no location support.');
    toast('Finding your location…');
    navigator.geolocation.getCurrentPosition(
      p => { setEnd(which, { name: 'Your location', lon: p.coords.longitude, lat: p.coords.latitude }); },
      () => toast('Location permission was not granted. Pick a point on the map instead.'), { enableHighAccuracy: true, timeout: 10000 });
  }

  // ------------------------------------------------------------------ map clicks
  async function clicked(e, menu) {
    if (nav) return;
    if (!menu && state.ready && map.queryRenderedFeatures(e.point, { layers: ['alt', 'sel'] }).length) return;
    const { lng, lat } = e.lngLat;
    if (popup) { popup.remove(); popup = null; }
    const inDirections = !$('directions').hidden;
    if (!menu && inDirections && (!state.from || !state.to)) return setEnd(state.from ? 'to' : 'from', await named(lng, lat));
    const place = await named(lng, lat);
    if (!menu && !inDirections && $('details').hidden) return showPlace(place, false);
    const box = el('div'); box.append(el('div', '', place.name));
    const row = el('div', 'row'); row.style.marginTop = '8px';
    for (const [which, label] of [['from', 'Start here'], ['to', 'Go here']]) {
      const b = el('button', 'pill', label);
      b.onclick = () => { popup.remove(); showDirections(); setEnd(which, place); };
      row.append(b);
    }
    box.append(row);
    popup = new maplibregl.Popup({ closeButton: true, maxWidth: '280px' }).setLngLat([lng, lat]).setDOMContent(box).addTo(map);
  }
  map.on('click', e => clicked(e, false));
  map.on('contextmenu', e => clicked(e, true));

  // ------------------------------------------------------------------ panel controls
  $('openDirections').onclick = () => { showDirections(); $('to').focus(); };
  $('closeDirections').onclick = closeDirections;
  $('placeTo').onclick = () => { const p = picked; showDirections(); setEnd('to', p); };
  $('placeFrom').onclick = () => { const p = picked; showDirections(); setEnd('from', p); };
  $('myLocation').onclick = () => locateMe('from');
  $('swap').onclick = () => { const a = state.from, b = state.to; setEnd('from', b, false); setEnd('to', a, false); planRoutes(); };
  document.querySelectorAll('.vehicle').forEach(b => b.onclick = () => {
    state.vehicle = b.dataset.key;
    document.querySelectorAll('.vehicle').forEach(o => { o.classList.toggle('on', o === b); o.setAttribute('aria-checked', o === b); });
    planRoutes();
  });
  $('whenMode').onchange = () => {
    const at = $('whenMode').value === 'at';
    $('whenAt').hidden = !at;
    if (at && !$('whenAt').value) $('whenAt').value = new Date(Date.now() + 5.5 * 3600e3).toISOString().slice(0, 16);   // now in IST
    planRoutes(); updateTraffic();
  };
  $('whenAt').onchange = () => { planRoutes(); updateTraffic(); };

  // ------------------------------------------------------------------ shareable links: ?from=lat,lon&to=lat,lon
  async function openFromUrl() {
    const q = new URLSearchParams(location.search);
    if (q.get('traffic')) { state.traffic = true; updateTraffic(); }
    const read = k => { const p = (q.get(k) || '').split(',').map(Number); return p.length === 2 && p.every(Number.isFinite) && q.get(k) ? p : null; };
    const a = read('from'), b = read('to');
    if (!a || !b) return;
    const v = document.querySelector(`.vehicle[data-key="${CSS.escape(q.get('vehicle') || '')}"]`);
    if (v) { state.vehicle = v.dataset.key; document.querySelectorAll('.vehicle').forEach(o => { o.classList.toggle('on', o === v); o.setAttribute('aria-checked', o === v); }); }
    if (q.get('departure')) { $('whenMode').value = 'at'; $('whenAt').hidden = false; $('whenAt').value = q.get('departure'); }
    if (ROUTES[q.get('route')]) state.selected = q.get('route');
    const view = q.get('view');
    showDirections();
    const [from, to] = await Promise.all([named(a[1], a[0]), named(b[1], b[0])]);
    setEnd('from', from, false); setEnd('to', to, false);
    await planRoutes();
    if (view === 'steps') showDetails();
    if (view === 'nav') startNav();
  }
})();
