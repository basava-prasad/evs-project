// EcoRoute AI - printable trip report: the same API as the map, laid out for paper.
(async () => {
  const $ = id => document.getElementById(id);
  const ROUTES = { fastest: { label: 'Fastest', color: '#1a73e8' }, eco: { label: 'Eco', color: '#188038' }, balanced: { label: 'Balanced', color: '#b0369c' } };
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  const q = new URLSearchParams(location.search);
  const selected = ROUTES[q.get('route')] ? q.get('route') : 'fastest';
  $('printBtn').onclick = () => window.print();
  const back = new URLSearchParams(q); back.delete('route'); back.set('route', selected);
  $('backLink').href = `/?${back}`;
  $('repDate').textContent = new Date().toLocaleString('en-IN', { dateStyle: 'medium', timeStyle: 'short' });
  async function api(url) {
    const res = await fetch(url); const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `Request failed (${res.status})`);
    return body;
  }
  const trip = new URLSearchParams({ from: q.get('from') || '', to: q.get('to') || '', vehicle: q.get('vehicle') || 'small', departure: q.get('departure') || '' });
  try {
    const [plan, from, to, sets] = await Promise.all([api(`/api/route?${trip}`), api(`/api/reverse?at=${trip.get('from')}`), api(`/api/reverse?at=${trip.get('to')}`), api('/api/datasets')]);
    const routes = plan.routes, r = routes.find(x => x.id === selected) || routes[0];
    for (const x of routes) if (ROUTES[x.id] && x.label) ROUTES[x.id].label = x.label;
    if (ROUTES.fastest.label.includes('Eco')) [ROUTES.fastest.color, ROUTES.eco.color] = [ROUTES.eco.color, ROUTES.fastest.color];  // green marks the eco choice
    const dep = new Date(plan.departure);
    $('repTrip').textContent = `${from.name} → ${to.name}`;
    $('repMeta').textContent = `${plan.vehicle.label} · departing ${dep.toLocaleString('en-IN', { weekday: 'short', day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit', timeZone: 'Asia/Kolkata' })} · chosen route: ${ROUTES[r.id].label}`;
    document.title = `EcoRoute AI report: ${from.name} to ${to.name}`;

    // 1. routes
    const t = el('table', 'rt');
    t.innerHTML = '<tr><th>Route</th><th class="num">Time</th><th class="num">Distance</th><th class="num">Fuel</th><th class="num">CO₂</th><th class="num">Score</th></tr>';
    for (const x of routes) {
      const tr = el('tr', x.id === r.id ? 'sel' : '');
      const name = el('td'); const k = el('span', 'key'); k.style.borderTopColor = ROUTES[x.id].color; if (Insights.DASH[x.id]) k.style.borderTopStyle = x.id === 'eco' ? 'dashed' : 'dotted';
      name.append(k, ROUTES[x.id].label);
      tr.append(name);
      for (const v of [Guidance.fmtDuration(x.duration_s), Guidance.fmtDistance(x.distance_m), `${x.fuel_l.toFixed(2)} L`, `${x.co2_kg.toFixed(2)} kg`, `${x.sustainability.score} (${x.sustainability.grade})`]) tr.append(el('td', 'num', v));
      t.append(tr);
    }
    $('repTable').append(t, el('p', 'muted', r.note), el('p', 'muted', `Main roads: ${r.via || 'local roads'}. Traffic: average ${Math.round(r.speed_ratio * 100)}% of free-flow speed, ${r.signals} signals, ${Math.round(r.delay_s / 60)} min traffic delay.`));
    $('repSketch').append(Insights.routeSketch(routes, ROUTES, r.id));
    $('secRoutes').hidden = false;

    // 2. score
    const sc = r.sustainability;
    const sum = el('div', 'score-sum'); const big = el('div', 'big-score', `${sc.score}/100`);
    sum.append(big, el('div', 'grade', `Grade ${sc.grade} · ${sc.label}`));
    const st = el('table', 'rt');
    st.innerHTML = '<tr><th>Part</th><th class="num">This route</th><th class="num">Best → worst</th><th class="num">Points</th></tr>';
    for (const p of sc.parts) {
      const tr = el('tr');
      tr.append(el('td', '', p.label), el('td', 'num', `${p.value} ${p.unit}`), el('td', 'num', `${p.best} → ${p.worst}`), el('td', 'num', `${p.points.toFixed(1)} / ${p.max}`));
      st.append(tr);
    }
    const tot = el('tr', 'sel'); tot.append(el('td', '', 'Total'), el('td'), el('td'), el('td', 'num', `${sc.score} / 100`)); st.append(tot);
    $('repScore').append(sum, st, el('p', 'muted', 'Each part earns points on a straight line between its best value (all points) and its worst value (none); the parts are added. Grades: A 80+, B 65+, C 50+, D 35+, E below 35. Benchmarks are project assumptions.'));
    $('secScore').hidden = false;

    // 4 + 5 do not need the hourly profile
    $('repModes').append(Insights.modes(plan.modes, 1)); $('secModes').hidden = false;
    $('repMeaning').append(Insights.meaning(r, plan.modes, ROUTES)); $('secMeaning').hidden = false;

    // 6. data
    const ul = el('ul', 'ds');
    for (const d of sets.datasets.filter(d => d.used_in_routing)) ul.append(el('li', '', `${d.title}: ${d.source}${d.license ? ` (licence: ${d.license.split(';')[0]})` : ''}.`));
    $('repData').append(ul, el('p', 'muted', 'Fuel and CO₂ come from a model trained on the Vehicle Energy Dataset (US driving data) applied to Bengaluru traffic predicted from collected TomTom readings; they have not been validated against drives in Bengaluru. Other travel modes use published average emission factors.'));
    $('secData').hidden = false;

    // 3. hourly profile (the slowest part)
    $('repTime').append(el('p', 'muted', 'Working out every hour of the day…')); $('secTime').hidden = false;
    const prof = await api(`/api/departure-profile?${trip}`);
    $('repTime').replaceChildren(Insights.bestTime(prof, routes, ROUTES, r.id));
  } catch (e) {
    $('repError').textContent = `Cannot build the report: ${e.message}`; $('repError').hidden = false; $('repTrip').textContent = 'Trip report';
  }
})();
