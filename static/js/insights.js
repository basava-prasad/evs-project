// EcoRoute AI - trip insights shared by the app and the printable report:
// best time to leave (hourly CO2 / time charts), other ways to travel, and what the CO2 means.
const Insights = (() => {
  const SVGNS = 'http://www.w3.org/2000/svg';
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  const svg = (tag, attrs = {}) => { const e = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
  const hourLabel = h => `${(h % 12) || 12} ${h < 12 ? 'am' : 'pm'}`;
  const DASH = { fastest: '', eco: '6 4', balanced: '2 4' };          // secondary encoding beside colour

  // tooltip shared by every chart on the page
  let tip;
  function showTip(html, x, y) {
    if (!tip) { tip = el('div', 'ins-tip'); tip.setAttribute('role', 'status'); document.body.append(tip); }
    tip.innerHTML = html; tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = `${Math.min(window.innerWidth - w - 8, Math.max(8, x + 14))}px`;
    tip.style.top = `${Math.max(8, y - h - 10)}px`;
  }
  const hideTip = () => { if (tip) tip.hidden = true; };

  const niceMax = v => { if (v <= 0) return 1; const p = 10 ** Math.floor(Math.log10(v)); return [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map(m => m * p).find(m => m >= v); };

  // one measure, one axis: a line per route over the 24 departure hours
  function lineChart({ hours, series, fmt, axisFmt, title, mark, best }) {
    const W = 640, H = 210, L = 46, R = 74, T = 12, B = 26;
    const all = series.flatMap(s => s.values);
    const lo = Math.min(...all), hi = Math.max(...all);
    const step = niceMax(((hi - lo) || hi || 1) / 4);
    const y0 = Math.max(0, Math.floor(lo / step) * step), y1 = Math.max(Math.ceil(hi / step) * step, y0 + step);
    const x = h => L + (h - hours[0]) / (hours[hours.length - 1] - hours[0]) * (W - L - R);
    const y = v => T + (1 - (v - y0) / (y1 - y0 || 1)) * (H - T - B);
    const box = el('figure', 'ins-chart');
    box.append(el('figcaption', 'ins-chart-title', title));
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': title });
    for (let v = y0; v <= y1 + step / 2; v += step) {               // recessive grid + y ticks
      const yy = y(v);
      s.append(svg('line', { x1: L, x2: W - R, y1: yy, y2: yy, class: 'grid' }));
      const t = svg('text', { x: L - 6, y: yy + 4, class: 'tick', 'text-anchor': 'end' }); t.textContent = axisFmt(v); s.append(t);
    }
    for (const h of hours.filter(h => h % 3 === 0)) {
      const t = svg('text', { x: x(h), y: H - 6, class: 'tick', 'text-anchor': 'middle' }); t.textContent = hourLabel(h); s.append(t);
    }
    if (mark !== undefined) {                                       // the departure time asked for
      s.append(svg('line', { x1: x(mark), x2: x(mark), y1: T, y2: H - B, class: 'mark' }));
      const t = svg('text', { x: x(mark) + 4, y: T + 10, class: 'tick strong' }); t.textContent = 'your time'; s.append(t);
    }
    const ends = [];
    for (const sr of series) {
      const d = sr.values.map((v, i) => `${i ? 'L' : 'M'}${x(hours[i]).toFixed(1)},${y(v).toFixed(1)}`).join('');
      s.append(svg('path', { d, fill: 'none', stroke: sr.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'stroke-dasharray': DASH[sr.id] || '' }));
      ends.push({ sr, yy: y(sr.values[sr.values.length - 1]) });
    }
    if (best) {                                                     // the lowest point of the highlighted series
      const sr = series.find(q => q.id === best.id); const i = hours.indexOf(best.hour);
      if (sr && i >= 0) s.append(svg('circle', { cx: x(best.hour), cy: y(sr.values[i]), r: 5, fill: sr.color, stroke: '#fff', 'stroke-width': 2 }));
    }
    ends.sort((a, b) => a.yy - b.yy);                                // end labels, spaced only if they would touch
    let prev = -1e9;
    for (const e of ends) {
      const yy = Math.max(e.yy, prev + 13); prev = yy;
      s.append(svg('line', { x1: W - R + 2, x2: W - R + 10, y1: e.yy, y2: yy, class: 'leader' }));
      const t = svg('text', { x: W - R + 13, y: yy + 4, class: 'endlabel' }); t.textContent = e.sr.label; s.append(t);
    }
    // hover: crosshair + tooltip with every route at that hour
    const cross = svg('line', { y1: T, y2: H - B, class: 'cross', visibility: 'hidden' }); s.append(cross);
    const hit = svg('rect', { x: L, y: T, width: W - L - R, height: H - T - B, fill: 'transparent' }); s.append(hit);
    const move = ev => {
      const r = s.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * W;
      const i = Math.max(0, Math.min(hours.length - 1, Math.round((px - L) / (W - L - R) * (hours.length - 1))));
      cross.setAttribute('x1', x(hours[i])); cross.setAttribute('x2', x(hours[i])); cross.setAttribute('visibility', 'visible');
      showTip(`<b>Leave at ${hourLabel(hours[i])}</b>` + series.map(sr => `<div><i style="background:${sr.color}"></i>${sr.label}: <b>${fmt(sr.values[i])}</b></div>`).join(''), ev.clientX, ev.clientY);
    };
    hit.addEventListener('mousemove', move); hit.addEventListener('mouseleave', () => { cross.setAttribute('visibility', 'hidden'); hideTip(); });
    box.append(s);
    return box;
  }

  function legend(series) {
    const lg = el('div', 'ins-legend');
    for (const sr of series) {
      const k = el('span'); const sw = svg('svg', { width: 22, height: 8 });
      sw.append(svg('line', { x1: 1, x2: 21, y1: 4, y2: 4, stroke: sr.color, 'stroke-width': 2, 'stroke-dasharray': DASH[sr.id] || '', 'stroke-linecap': 'round' }));
      k.append(sw, document.createTextNode(sr.label)); lg.append(k);
    }
    return lg;
  }

  // ---------------------------------------------------------------- 1. best time to leave
  function bestTime(profile, routes, ROUTES, selected) {
    hideTip();
    const box = el('div', 'ins-section');
    const ids = Object.keys(profile.routes);
    const series = key => ids.map(id => ({ id, label: ROUTES[id].label, color: ROUTES[id].color, values: profile.routes[id][key] }));
    const sel = profile.routes[selected] ? selected : ids[0];
    const co2 = profile.routes[sel].co2_kg, mins = profile.routes[sel].duration_s.map(v => v / 60);
    const day = profile.hours.filter(h => h >= 6 && h <= 22);
    const bestDay = day.reduce((a, h) => co2[h] < co2[a] ? h : a, day[0]);
    const worstDay = day.reduce((a, h) => co2[h] > co2[a] ? h : a, day[0]);
    const now = profile.departure_hour;
    const saving = (co2[now] - co2[bestDay]) / co2[now] * 100;
    const tiles = el('div', 'ins-tiles');
    const tile = (label, value, sub) => { const t = el('div', 'ins-tile'); t.append(el('div', 'lbl', label), el('div', 'val', value), el('div', 'sub', sub || '')); tiles.append(t); };
    tile('Cleanest time (6 am–10 pm)', hourLabel(bestDay), `${co2[bestDay].toFixed(2)} kg CO₂ · ${Math.round(mins[bestDay])} min`);
    tile('Dirtiest time', hourLabel(worstDay), `${co2[worstDay].toFixed(2)} kg CO₂ · ${Math.round(mins[worstDay])} min`);
    tile(`Leaving at ${hourLabel(now)}`, `${co2[now].toFixed(2)} kg`, saving > 0.5 ? `${saving.toFixed(0)}% more than at ${hourLabel(bestDay)}` : 'already about the cleanest time');
    box.append(el('p', 'ins-lead', `${ROUTES[sel].label} route, ${profile.vehicle.toLowerCase()}, ${new Date(profile.date).toLocaleDateString('en-IN', { weekday: 'long', day: 'numeric', month: 'short' })}. ` +
      `Traffic changes with the hour, and slow stop-and-go driving burns more fuel per km, so the same trip emits ${((co2[worstDay] / co2[bestDay] - 1) * 100).toFixed(0)}% more CO₂ at ${hourLabel(worstDay)} than at ${hourLabel(bestDay)}.`));
    box.append(tiles, legend(series('co2_kg')));
    const charts = el('div', 'ins-charts');
    charts.append(lineChart({ hours: profile.hours, series: series('co2_kg'), title: 'CO₂ by departure hour (kg)', fmt: v => `${v.toFixed(2)} kg`, axisFmt: v => v.toFixed(2), mark: now, best: { id: sel, hour: bestDay } }));
    charts.append(lineChart({ hours: profile.hours, series: series('duration_s').map(s => ({ ...s, values: s.values.map(v => v / 60) })), title: 'Travel time by departure hour (min)', fmt: v => `${Math.round(v)} min`, axisFmt: v => Math.round(v), mark: now }));
    box.append(charts);
    box.append(table(['Leave at', ...ids.flatMap(id => [`${ROUTES[id].label} CO₂ (kg)`, `${ROUTES[id].label} min`])],
      profile.hours.map(h => [hourLabel(h), ...ids.flatMap(id => [profile.routes[id].co2_kg[h].toFixed(2), Math.round(profile.routes[id].duration_s[h] / 60)])])));
    box.append(el('p', 'ins-note', 'Each route is the one planned for your departure time, re-costed with the traffic the model predicts for every hour of that day (no live readings, so the hours compare like with like).'));
    return box;
  }

  function table(head, rows) {
    const d = el('details', 'ins-table'); d.append(el('summary', '', 'Show the numbers as a table'));
    const t = el('table'); const tr = el('tr'); head.forEach(h => tr.append(el('th', '', h))); t.append(tr);
    rows.forEach(r => { const row = el('tr'); r.forEach(v => row.append(el('td', '', String(v)))); t.append(row); });
    d.append(t); return d;
  }

  // ---------------------------------------------------------------- 2. other ways to travel
  function modes(data, passengers = 1) {
    hideTip();
    const box = el('div', 'ins-section');
    const rows = data.modes.map(m => ({ ...m, kg: m.key === 'car' ? m.co2_kg / passengers : m.co2_kg }));
    const car = rows[0];
    const best = rows.filter(r => r.available && r.kg > 0).sort((a, b) => a.kg - b.kg)[0];
    box.append(el('p', 'ins-lead', `The same ${data.distance_km.toFixed(1)} km trip, CO₂ per person. ` +
      (best ? `Taking the ${best.label} instead of driving cuts it by ${Math.round((1 - best.kg / car.kg) * 100)}%; cycling or walking cuts it to zero.` : '')));
    const max = Math.max(...rows.map(r => r.kg), 0.001);
    const list = el('div', 'ins-bars');
    for (const r of rows) {
      const row = el('div', `ins-bar${r.available ? '' : ' off'}${r.key === 'car' ? ' car' : ''}`);
      const name = el('div', 'name'); name.append(el('b', '', r.label), el('span', '', `≈ ${r.minutes} min`));
      const track = el('div', 'track'); const bar = el('i'); bar.style.width = `${r.kg / max * 100}%`; track.append(bar);
      const val = el('div', 'val', r.kg === 0 ? '0 kg' : `${r.kg < 0.1 ? r.kg.toFixed(3) : r.kg.toFixed(2)} kg`);
      row.append(name, track, val);
      if (r.note) row.append(el('div', 'note', r.note));
      row.addEventListener('mousemove', ev => showTip(`<b>${r.label}</b><div>${r.kg.toFixed(3)} kg CO₂ ${r.key === 'car' ? `per person (${passengers} in the car)` : 'per person'}</div><div>≈ ${r.minutes} min door to door</div><div class="src">${r.source}</div>`, ev.clientX, ev.clientY));
      row.addEventListener('mouseleave', hideTip);
      list.append(row);
    }
    box.append(list);
    box.append(table(['Mode', 'CO₂ per person (kg)', 'Minutes', 'Note', 'Basis'], rows.map(r => [r.label, r.kg.toFixed(3), r.minutes, r.note, r.source])));
    box.append(el('p', 'ins-note', data.caveat + ' Times for bus, metro, cycling and walking are rough door-to-door averages.'));
    return box;
  }

  // ---------------------------------------------------------------- 3. what the CO2 means
  function meaning(route, data, ROUTES) {
    hideTip();
    const box = el('div', 'ins-section'), im = route.impact;
    box.append(el('p', 'ins-lead', `The ${ROUTES[route.id].label.toLowerCase()} route emits ${route.co2_kg.toFixed(2)} kg of CO₂ one way. That is about the same as:`));
    const tiles = el('div', 'ins-tiles');
    const tile = (val, lbl) => { const t = el('div', 'ins-tile'); t.append(el('div', 'val', val), el('div', 'lbl', lbl)); tiles.append(t); };
    tile(`${im.tree_days} days`, 'of the CO₂ one mature tree absorbs');
    tile(fmtInt(im.phone_charges), 'smartphone charges');
    tile(`${fmtInt(im.led_hours)} h`, 'of a 9 W LED bulb');
    box.append(tiles);
    box.append(el('h4', '', 'If this is your daily commute'));
    const year = el('div', 'ins-tiles');
    const t1 = el('div', 'ins-tile big'); t1.append(el('div', 'val', `${fmtInt(im.commute_year_kg)} kg`), el('div', 'lbl', 'CO₂ a year (there and back, 250 working days)'));
    const t2 = el('div', 'ins-tile big'); t2.append(el('div', 'val', fmtInt(im.commute_year_trees)), el('div', 'lbl', 'trees needed all year to absorb it'));
    year.append(t1, t2);
    box.append(year);
    if (data) {
      const swaps = data.modes.filter(m => m.key !== 'car' && m.available).map(m => ({ ...m, save: (route.co2_kg - m.co2_kg) * 2 * 250 })).filter(m => m.save > 0).sort((a, b) => b.save - a.save);
      const ul = el('ul', 'ins-swaps');
      for (const m of swaps.slice(0, 4)) ul.append(el('li', '', `Switch to ${m.label}: save ${fmtInt(m.save)} kg CO₂ a year (≈ ${Math.round(m.save / 21)} trees' worth)`));
      if (swaps.length) { box.append(el('h4', '', 'What switching would save in a year')); box.append(ul); }
    }
    box.append(el('p', 'ins-note', 'Equivalents are rounded everyday comparisons: a mature tree absorbs about 21 kg CO₂ a year (real trees vary widely); phone and bulb use the Indian grid (0.716 kg CO₂/kWh, CEA).'));
    return box;
  }
  const fmtInt = v => Math.round(v).toLocaleString('en-IN');

  // a small route sketch without map tiles (for print)
  function routeSketch(routes, ROUTES, selected) {
    const all = routes.flatMap(r => r.coords);
    const xs = all.map(c => c[0]), ys = all.map(c => c[1]);
    const k = Math.cos(12.97 * Math.PI / 180);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const W = 420, H = 260, pad = 16, sc = Math.min((W - 2 * pad) / ((x1 - x0) * k || 1e-6), (H - 2 * pad) / ((y1 - y0) || 1e-6));
    const px = c => [pad + (c[0] - x0) * k * sc + ((W - 2 * pad) - (x1 - x0) * k * sc) / 2, H - pad - (c[1] - y0) * sc - ((H - 2 * pad) - (y1 - y0) * sc) / 2];
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, class: 'ins-sketch', role: 'img', 'aria-label': 'Sketch of the routes' });
    for (const r of [...routes].sort((a, b) => (a.id === selected) - (b.id === selected))) {
      const d = r.coords.map((c, i) => `${i ? 'L' : 'M'}${px(c).map(v => v.toFixed(1)).join(',')}`).join('');
      s.append(svg('path', { d, fill: 'none', stroke: ROUTES[r.id].color, 'stroke-width': r.id === selected ? 4 : 2.5, 'stroke-opacity': r.id === selected ? 1 : 0.6, 'stroke-dasharray': DASH[r.id] || '', 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    }
    const a = px(routes[0].coords[0]), b = px(routes[0].coords[routes[0].coords.length - 1]);
    s.append(svg('circle', { cx: a[0], cy: a[1], r: 6, fill: '#fff', stroke: '#202124', 'stroke-width': 3 }));
    s.append(svg('circle', { cx: b[0], cy: b[1], r: 6, fill: '#d93025', stroke: '#fff', 'stroke-width': 2 }));
    return s;
  }

  return { bestTime, modes, meaning, legend, routeSketch, hourLabel, hideTip, DASH };
})();
if (typeof module !== 'undefined') module.exports = Insights;
