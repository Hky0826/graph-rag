// Draws a small graph as words joined by lines. Each name is a link to its page.
'use strict';

function drawMap(svg, graph) {
  const NS = 'http://www.w3.org/2000/svg';
  const make = (parent, tag, attrs = {}) => {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    return parent.appendChild(node);
  };
  svg.replaceChildren();
  const width = svg.clientWidth || 400;
  const height = Math.round(Math.max(180, Math.min(width * 1.05, 90 + graph.nodes.length * 34)));
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.style.height = height + 'px';

  const arrow = make(make(svg, 'defs'), 'marker',
    { id: 'arrow', viewBox: '0 0 8 8', refX: 8, refY: 4, markerWidth: 7, markerHeight: 7, orient: 'auto' });
  make(arrow, 'path', { d: 'M0 0 8 4 0 8z' });
  const lines = make(svg, 'g'), verbs = make(svg, 'g'), names = make(svg, 'g');

  const nodes = graph.nodes.map(n => {
    const link = make(names, 'a', { href: '#/name/' + encodeURIComponent(n.id) });
    if (graph.focus.includes(n.id)) link.setAttribute('class', 'focus');
    const box = make(link, 'rect'), text = make(link, 'text');
    text.textContent = n.label;
    return { id: n.id, link, box, w: text.getComputedTextLength() + 12, h: 24 };
  });
  const byId = new Map(nodes.map(n => [n.id, n]));
  const edges = graph.edges.map(e => ({ ...e, a: byId.get(e.source), b: byId.get(e.target) }));

  // The layout depends on where it starts, so try a few starts and keep the tidiest.
  let best = Infinity, places;
  for (let turn = 0; turn < 14 && best > 0; turn++) {
    arrange(nodes, edges, width, height, turn);
    const mess = untidiness(nodes, edges);
    if (mess < best) { best = mess; places = nodes.map(n => [n.x, n.y]); }
  }
  nodes.forEach((n, i) => { [n.x, n.y] = places[i]; });

  // Where the line from the middle of a word leaves its box.
  const leave = (from, to) => {
    const x = to.x - from.x || 0.01, y = to.y - from.y || 0.01;
    const t = Math.min((from.w / 2 + 3) / Math.abs(x), (from.h / 2 + 2) / Math.abs(y), 0.5);
    return [from.x + x * t, from.y + y * t];
  };
  for (const { a, b, relation, stated } of edges) {
    const [x1, y1] = leave(a, b), [x2, y2] = leave(b, a);
    const line = make(lines, 'line', { x1, y1, x2, y2 });
    if (!stated) continue;
    line.setAttribute('class', 'stated');
    line.setAttribute('marker-end', 'url(#arrow)');
    const verb = make(verbs, 'text', { class: 'verb', x: (x1 + x2) / 2, y: (y1 + y2) / 2 });
    verb.textContent = relation;
    // Drop the verb where it would hide the line or run into the names.
    if (Math.abs(x2 - x1) < verb.getComputedTextLength() + 24 && Math.abs(y2 - y1) < 34) verb.remove();
  }
  for (const n of nodes) {
    n.link.lastChild.setAttribute('x', n.x);
    n.link.lastChild.setAttribute('y', n.y);
    for (const [key, value] of Object.entries({ x: n.x - n.w / 2, y: n.y - n.h / 2, width: n.w, height: n.h })) {
      n.box.setAttribute(key, value);
    }
  }
}

function arrange(nodes, edges, width, height, turn) {
  nodes.forEach((n, i) => {
    const angle = i * (2.4 + turn * 0.37) + turn, reach = Math.sqrt(i / nodes.length) * 0.42;
    n.x = width * (0.5 + reach * Math.cos(angle));
    n.y = height * (0.5 + reach * Math.sin(angle));
  });
  const rest = Math.min(120, Math.sqrt(width * height / nodes.length) * 0.8);
  for (let step = 0; step < 240; step++) {
    const heat = 1 - step / 240;
    for (const n of nodes) { n.dx = (width / 2 - n.x) * 0.02; n.dy = (height / 2 - n.y) * 0.03; }
    for (const a of nodes) for (const b of nodes) {
      if (a === b) continue;
      const x = a.x - b.x || 0.1, y = a.y - b.y || 0.1, d = Math.hypot(x, y), push = rest * rest / d * 0.07;
      a.dx += x / d * push; a.dy += y / d * push;
    }
    for (const { a, b } of edges) {
      const x = b.x - a.x, y = b.y - a.y, d = Math.hypot(x, y) || 1;
      const pull = (d - rest - (a.w + b.w) / 5) * 0.12;
      a.dx += x / d * pull; a.dy += y / d * pull; b.dx -= x / d * pull; b.dy -= y / d * pull;
    }
    for (const n of nodes) {
      const d = Math.hypot(n.dx, n.dy) || 1, move = Math.min(d, 1 + 14 * heat);
      n.x += n.dx / d * move; n.y += n.dy / d * move;
    }
    for (const a of nodes) for (const b of nodes) {
      const x = (a.w + b.w) / 2 + 8 - Math.abs(a.x - b.x), y = 34 - Math.abs(a.y - b.y);
      if (a === b || x <= 0 || y <= 0) continue;
      const push = (a.y < b.y ? -1 : 1) * y / 2;
      a.y += push; b.y -= push;
    }
    for (const n of nodes) {
      n.x = Math.max(n.w / 2, Math.min(width - n.w / 2, n.x));
      n.y = Math.max(16, Math.min(height - 16, n.y));
    }
  }
}

// Counts crossing lines, lines that run behind a name, and names that overlap.
function untidiness(nodes, edges) {
  const side = (p, q, r) => Math.sign((q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x));
  let total = 0;
  edges.forEach((e, i) => {
    for (const f of edges.slice(i + 1)) {
      if (e.a === f.a || e.a === f.b || e.b === f.a || e.b === f.b) continue;
      if (side(e.a, e.b, f.a) !== side(e.a, e.b, f.b) && side(f.a, f.b, e.a) !== side(f.a, f.b, e.b)) total += 1;
    }
    for (const n of nodes) {
      if (n === e.a || n === e.b) continue;
      const x = e.b.x - e.a.x, y = e.b.y - e.a.y;
      const t = Math.max(0, Math.min(1, ((n.x - e.a.x) * x + (n.y - e.a.y) * y) / (x * x + y * y || 1)));
      if (Math.abs(n.x - e.a.x - t * x) < n.w / 2 + 4 && Math.abs(n.y - e.a.y - t * y) < 16) total += 2;
    }
  });
  nodes.forEach((a, i) => nodes.slice(i + 1).forEach(b => {
    if (Math.abs(a.x - b.x) < (a.w + b.w) / 2 && Math.abs(a.y - b.y) < 24) total += 4;
  }));
  return total;
}
