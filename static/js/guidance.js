// Navigation maths and wording: no DOM, no map. Used by app.js and tested with Node.
(function (root) {
  const R = 6371008.8, rad = d => d * Math.PI / 180;

  function distance(a, b) {                       // metres between [lon, lat] points
    const x = rad(b[0] - a[0]) * Math.cos(rad((a[1] + b[1]) / 2)), y = rad(b[1] - a[1]);
    return R * Math.hypot(x, y);
  }
  function bearing(a, b) {
    const x = (b[0] - a[0]) * Math.cos(rad((a[1] + b[1]) / 2)), y = b[1] - a[1];
    return (Math.atan2(x, y) * 180 / Math.PI + 360) % 360;
  }
  function fmtDistance(m) {
    if (m < 100) return `${Math.max(10, Math.round(m / 10) * 10)} m`;
    if (m < 975) return `${Math.round(m / 50) * 50} m`;
    return `${(m / 1000).toFixed(m < 9950 ? 1 : 0)} km`;
  }
  function fmtDuration(s) {
    const min = Math.max(1, Math.round(s / 60));
    return min < 60 ? `${min} min` : `${Math.floor(min / 60)} h ${min % 60} min`;
  }
  const lowerFirst = t => t.charAt(0).toLowerCase() + t.slice(1);
  function sentence(dist, step) {                 // "In 100 m, turn right onto MG Road"
    if (step.type === 'arrive') {
      const side = step.modifier === 'left' || step.modifier === 'right' ? `, on the ${step.modifier}` : '';
      return dist > 30 ? `In ${fmtDistance(dist)}, you will arrive at your destination${side}` : step.text;
    }
    return dist > 30 ? `In ${fmtDistance(dist)}, ${lowerFirst(step.text)}` : step.text;
  }

  function prepare(route) {
    const c = route.coords, cum = [0];
    for (let i = 1; i < c.length; i++) cum.push(cum[i - 1] + distance(c[i - 1], c[i]));
    const steps = route.steps.map(s => ({ ...s, at: cum[Math.min(s.i, cum.length - 1)] }));
    return { coords: c, cum, steps, total: cum[cum.length - 1] };
  }
  function segmentAt(p, s) {
    let lo = 0, hi = p.cum.length - 2;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (p.cum[m] <= s) lo = m; else hi = m - 1; }
    return Math.max(0, lo);
  }
  function locate(p, s) {                          // position and heading after s metres
    s = Math.min(Math.max(s, 0), p.total);
    const i = segmentAt(p, s), a = p.coords[i], b = p.coords[i + 1] || a;
    const len = (p.cum[i + 1] || p.cum[i]) - p.cum[i], t = len > 0 ? (s - p.cum[i]) / len : 0;
    const ahead = segmentAt(p, Math.min(s + 12, p.total));
    return {
      point: [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t],
      bearing: bearing(p.coords[ahead], p.coords[ahead + 1] || p.coords[ahead]), index: i,
    };
  }
  function project(p, point, hint) {               // nearest spot of the route to a GPS fix
    const k = Math.cos(rad(point[1]));
    let best = { s: 0, offset: Infinity, score: Infinity };
    for (let i = 0; i < p.coords.length - 1; i++) {
      const a = p.coords[i], b = p.coords[i + 1];
      const ax = (a[0] - point[0]) * k, ay = a[1] - point[1], bx = (b[0] - point[0]) * k, by = b[1] - point[1];
      const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
      const t = l2 > 0 ? Math.min(1, Math.max(0, -(ax * dx + ay * dy) / l2)) : 0;
      const offset = R * rad(Math.hypot(ax + t * dx, ay + t * dy));
      const s = p.cum[i] + t * (p.cum[i + 1] - p.cum[i]);
      // prefer continuing forwards from the last position when the route passes the same place twice
      const score = offset + (hint === undefined ? 0 : Math.min(40, Math.abs(s - hint) / 50) + (s < hint - 60 ? 20 : 0));
      if (score < best.score) best = { s, offset, score };
    }
    return best;
  }
  function guidance(p, s) {
    let n = p.steps.findIndex(st => st.at > s + 3);
    if (n < 0) n = p.steps.length - 1;
    const next = p.steps[n], current = p.steps[Math.max(0, n - 1)];
    const toNext = Math.max(0, next.at - s);
    const after = p.steps[n + 1];
    const then = after && after.at - next.at < 150 ? after : null;
    let seconds = 0;
    const len = next.at - current.at;
    if (len > 0) seconds += current.duration_s * Math.min(1, toNext / len);
    for (let i = n; i < p.steps.length; i++) seconds += p.steps[i].duration_s;
    return { index: n, next, current, toNext, then, remaining: Math.max(0, p.total - s), seconds };
  }
  // Which spoken prompt is due. `said` remembers prompts already given.
  function announcement(g, said) {
    const levels = [[40, 'now'], [130, '100'], [550, '500']];
    for (const [limit, tag] of levels) {
      if (g.toNext <= limit) {
        const key = `${g.index}:${tag}`;
        if (said.has(key)) return null;
        if (tag === '500' && (g.next.at - g.current.at < 650 || g.toNext < 250)) return null;
        for (const [l, t] of levels) if (l >= limit) said.add(`${g.index}:${t}`);
        const then = tag === 'now' && g.then ? `, then ${lowerFirst(g.then.text)}` : '';
        return (tag === 'now' ? g.next.text : sentence(g.toNext, g.next)) + then;
      }
    }
    return null;
  }

  function icon(type, modifier, color = 'currentColor') {
    const svg = body => `<svg viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
    if (type === 'arrive') return svg(`<path d="M12 21s-6.5-6-6.5-11a6.5 6.5 0 0 1 13 0c0 5-6.5 11-6.5 11z"/><circle cx="12" cy="10" r="2"/>`);
    if (type === 'roundabout') return svg(`<circle cx="12" cy="11" r="4.5"/><path d="M12 21v-5.500M12 6.500V3M9 5.500 12 2.500l3 3"/>`);
    const straight = '<path d="M12 21V4M6.5 9.5 12 4l5.5 5.5"/>';
    const right = '<path d="M7 21v-8a3 3 0 0 1 3-3h8M13.500 5l5 5-5 5"/>';
    const slight = '<path d="M8 21v-8l8-8M9 5h7v7"/>';
    const sharp = '<path d="M7 21V7l10 10M17 9.500V17H9.500"/>';
    const uturn = '<path d="M17 21V9a5 5 0 0 0-10 0v8M3 13.500l4 4 4-4"/>';
    if (modifier === 'uturn') return svg(`<g transform="translate(24 0) scale(-1 1)">${uturn}</g>`);   // India drives on the left: U-turns go right
    const shape = modifier.startsWith('slight') ? slight : modifier.startsWith('sharp') ? sharp : modifier === 'straight' ? straight : right;
    return svg(modifier.endsWith('left') ? `<g transform="translate(24 0) scale(-1 1)">${shape}</g>` : shape);
  }

  const api = { distance, bearing, fmtDistance, fmtDuration, sentence, prepare, locate, project, guidance, announcement, icon };
  if (typeof module !== 'undefined') module.exports = api; else root.Guidance = api;
})(this);
