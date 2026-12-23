'use strict';

const $ = id => document.getElementById(id);
const view = $('view');
let corpus;            // /api/overview
let idOf;              // name as written -> id
let order = 'alphabet';
let everyName = false;
let draft = '';        // the answer being checked, kept while you look around
let checked = null;

// Document text only ever enters the page as text nodes, never as markup.
function h(tag, props, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.flat().filter(c => c !== null && c !== undefined));
  return node;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error), { answered: true });
  return data;
}

async function get(url, options) {
  const data = await request(url, options);
  if (data.version !== corpus?.version) await loadCorpus();  // first visit, or files changed on disk
  return data;
}

async function loadCorpus() {
  corpus = await request('/api/overview');
  idOf = new Map(corpus.names.map(n => [n.label, n.id]));
  $('about').textContent = `${corpus.source === 'demo' ? 'Demo documents' : corpus.source}: ` +
    `${count(corpus.files, 'file')}, ${count(corpus.passages, 'passage')}, ${count(corpus.names.length, 'name')}.`;
}

const count = (n, one, many = one + 's') => `${n.toLocaleString()} ${n === 1 ? one : many}`;
// Lets SESSION_COOKIE_SECURE wrap at an underscore instead of mid-word.
const breakable = label => label.split(/(?<=_)/).flatMap((part, i) => i ? [h('wbr'), part] : [part]);
const nameLink = (label, id = idOf.get(label)) =>
  h('a', { className: 'name', href: '#/name/' + encodeURIComponent(id) }, label);

function show(title, ...content) {
  document.title = title ? `${title} - graph-rag` : 'graph-rag';
  view.replaceChildren(...content);
}

function map(graph) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'map');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Map of related names: ' + graph.nodes.map(n => n.label).join(', '));
  let last = 0;
  new ResizeObserver(() => {
    if (svg.clientWidth && svg.clientWidth !== last) { last = svg.clientWidth; drawMap(svg, graph); }
  }).observe(svg);
  return svg;
}

// ---- passages

const escape = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

function richText(text, passage) {
  const names = passage.names.slice().sort((a, b) => b.length - a.length);
  const parts = [...names, ...passage.marks].map(escape);
  if (!parts.length) return [text];
  const marks = new Set(passage.marks);
  return text.split(new RegExp(`(?<![\\w-])(${parts.join('|')})(?![\\w-])`)).map((piece, i) => {
    if (i % 2 === 0) return piece;
    const inner = marks.has(piece) ? h('mark', {}, piece) : piece;
    return names.includes(piece)
      ? h('a', { className: 'name', href: '#/name/' + encodeURIComponent(idOf.get(piece)) }, inner)
      : inner;
  });
}

function passageBody(passage) {
  const body = h('div', { className: 'body' });
  passage.text.split(/^```\n([\s\S]*?)\n```$/m).forEach((part, i) => {
    if (i % 2) { body.append(h('pre', { tabIndex: 0 }, part)); return; }
    for (const paragraph of part.split('\n\n').filter(p => p.trim())) {
      let list = null;
      for (const line of paragraph.trim().split('\n')) {
        const item = line.match(/^\s*(?:[-*+]|\d+[.)])\s+(.*)/);
        if (item) {
          list ??= body.appendChild(h('ul'));
          list.append(h('li', {}, richText(item[1], passage)));
        } else {
          list = null;
          body.append(h('p', {}, richText(line, passage)));
        }
      }
    }
  });
  return body;
}

const pageLink = (doc, line, label) =>
  h('a', { href: `#/page/${encodeURIComponent(doc)}/${line}` }, label);

function passageView(passage) {
  const ranks = Object.entries(passage.ranks).map(([channel, rank]) => `${channel} #${rank}`).join(', ');
  return h('article', { className: 'passage' },
    h('div', { className: 'top' },
      h('h2', {}, passage.section || passage.title || passage.where),
      h('span', { className: 'mono soft', title: ranks && 'Rank by channel: ' + ranks },
        pageLink(passage.page, passage.line, passage.where))),
    passageBody(passage));
}

function sentence(link) {
  return [nameLink(link.source), ` ${link.relation} `, nameLink(link.target)];
}

function place(link) {
  const more = link.where.length - 1;
  return h('span', { className: 'mono soft' }, link.where[0] + (more ? ` and ${more} more` : ''));
}

// ---- pages

function indexPage() {
  const several = corpus.names.filter(n => n.count > 1);
  const trimmed = corpus.names.length > 80 && several.length > 20;
  const names = trimmed && !everyName ? several : corpus.names;
  const byId = new Map(names.map(n => [n.id, n]));
  const entry = n => h('a', { href: '#/name/' + encodeURIComponent(n.id) },
    h('span', {}, breakable(n.label)), h('span', { title: count(n.count, 'passage') }, n.count));

  let groups;
  if (order === 'cluster') {
    groups = corpus.clusters.map(ids => ids.filter(id => byId.has(id)).map(id => byId.get(id)))
      .filter(members => members.length > 2)
      .map(([first, ...others]) => [breakable(first.label), others]);
  } else {
    const letters = new Map();
    const sorted = names.slice().sort((a, b) => a.label.localeCompare(b.label, undefined, { sensitivity: 'base' }));
    for (const n of sorted) {
      const letter = /[a-z]/i.test(n.label[0]) ? n.label[0].toUpperCase() : '#';
      letters.set(letter, [...(letters.get(letter) || []), n]);
    }
    groups = [...letters];
  }

  const redraw = change => () => { change(); indexPage(); };
  const other = order === 'cluster' ? ['alphabet', 'Sort A to Z'] : ['cluster', 'Group related names'];
  const example = corpus.example?.question;
  const title = h('div', { className: 'above' }, h('h1', {}, 'Names in these documents'),
    h('button', { className: 'plain', onclick: redraw(() => { order = other[0]; }) }, other[1]),
    trimmed ? h('button', { className: 'plain', onclick: redraw(() => { everyName = !everyName; }) },
      everyName ? 'Hide names found only once' : `Show all ${corpus.names.length}`) : null);

  show('', h('div', { className: 'split' },
    h('div', {},
      title,
      example ? h('p', {}, 'This is the demo. Try ',
        h('a', { href: '#/search/' + encodeURIComponent(example) }, example)) : null,
      groups.length
        ? h('div', { className: 'index' + (names.length > 60 ? ' long' : '') },
            groups.map(([heading, members]) => h('section', {}, h('h2', {}, heading), members.map(entry))))
        : h('p', {}, 'No names found. Search still works. Names are capitalized words such as product or service names.')),
    corpus.map.nodes.length ? h('aside', {}, map(corpus.map)) : null));
}

async function searchPage(query) {
  const data = await get('/api/search?q=' + encodeURIComponent(query));
  const hasMap = data.map.nodes.length > 1;
  show(query, h('div', { className: hasMap ? 'split' : '' },
    h('div', {},
      data.connections.length ? h('ul', { className: 'links' },
        data.connections[0].map(link => h('li', {}, sentence(link), place(link)))) : null,
      data.passages.length ? data.passages.map(passageView)
        : h('p', {}, 'Nothing matches. Try fewer or different words.')),
    hasMap ? h('aside', {}, map(data.map)) : null));
}

async function docPage(id, line) {
  const data = await get('/api/page?id=' + encodeURIComponent(id));
  const wanted = data.passages.findLast(p => p.line <= line);
  let section = data.title, target;
  const parts = data.passages.flatMap(passage => {
    const heading = passage.section && passage.section !== section ? h('h2', {}, section = passage.section) : null;
    const body = passageBody(passage);
    if (passage === wanted) { body.classList.add('wanted'); target = heading || body; }
    return [heading, body];
  });
  const hasMap = data.map.nodes.length > 1;
  show(data.title, h('div', { className: hasMap ? 'split' : '' },
    h('div', { className: 'page' },
      h('div', { className: 'above' }, h('h1', {}, data.title), h('span', { className: 'mono soft' }, data.id)), parts),
    hasMap ? h('aside', {}, map(data.map)) : null));
  if (wanted !== data.passages[0]) target?.scrollIntoView();
}

async function namePage(id) {
  const data = await get('/api/entity?id=' + encodeURIComponent(id));
  const stated = data.relations.filter(r => r.stated), nearby = data.relations.filter(r => !r.stated);
  show(data.label, h('div', { className: 'split' },
    h('div', {},
      h('div', { className: 'above' }, h('h1', {}, breakable(data.label)),
        h('span', { className: 'soft' }, count(data.count, 'passage'))),
      stated.length ? h('ul', { className: 'links' },
        stated.map(link => h('li', {}, sentence(link), place(link)))) : null,
      nearby.length ? h('p', {}, 'Appears with ', nearby.slice(0, 24).flatMap((link, i) =>
        [i ? ', ' : '', nameLink(link.source === data.label ? link.target : link.source)]), '.') : null,
      data.passages.map(passageView),
      data.count > data.passages.length
        ? h('p', { className: 'soft' }, `Showing the ${data.passages.length} passages that mention it most.`) : null),
    h('aside', {}, map(data.map))));
}

function claimView(claim) {
  const [kind, verdict] = { SUPPORTED: ['ok', 'Matches the source'], WEAKLY_SUPPORTED: ['weak', 'Partly matches'],
                            UNSUPPORTED: ['no', 'Not supported'] }[claim.status];
  return h('div', { className: 'claim ' + (claim.waiting ? '' : kind) },
    h('div', { className: 'said' }, h('span', {}, claim.sentence)),
    claim.waiting ? h('div', { className: 'note soft' }, 'Reading the source')
      : h('div', { className: 'note' }, h('b', {}, verdict), claim.reason ? h('br') : null, claim.reason),
    claim.source ? h('details', {},
      h('summary', { className: 'mono soft' }, (kind === 'no' ? 'closest passage: ' : '') + claim.source.where),
      passageView(claim.source)) : null);
}

function checkPage() {
  const results = h('div');
  const input = h('textarea', { id: 'answer', value: draft, oninput: () => { draft = input.value; } });
  const render = () => {
    if (!checked) return;
    const bad = checked.claims.filter(c => c.status === 'UNSUPPORTED' && !c.waiting).length;
    const waiting = checked.claims.filter(c => c.waiting).length;
    results.replaceChildren(
      h('h2', { style: 'margin:28px 0 12px' }, checked.claims.length
        ? `${bad} of ${count(checked.claims.length, 'sentence')} not supported` + (waiting ? ` so far, ${waiting} to go` : '') : 'Nothing to check in that text.'),
      ...checked.claims.map(claimView));
  };
  const run = event => {
    event?.preventDefault();
    if (!draft.trim()) return;
    check().catch(error => {
      checked = null;
      results.replaceChildren(h('p', { style: 'margin-top:20px' }, error.answered ? error.message : 'The server did not answer.'));
    });
  };
  const check = async () => {
    const post = body => get('/api/check', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                             body: JSON.stringify(body) });
    const mine = checked = await post({ answer: draft });
    if (corpus.judge) mine.claims.forEach(c => { c.waiting = true; });
    render();
    // A language model takes a few seconds for each sentence, so show them as they come in.
    for (let i = 0; corpus.judge && i < mine.claims.length && checked === mine; i++) {
      const [claim] = (await post({ answer: mine.claims[i].sentence, ask: true })).claims;
      mine.claims[i] = claim;
      if (checked === mine) render();
    }
  };
  show('Check an answer',
    h('h1', {}, 'Check an answer'),
    h('form', { onsubmit: run, style: 'max-width:760px;margin-top:12px' },
      h('label', { htmlFor: 'answer' },
        'Paste what a model wrote about these documents. Each sentence is compared with the passages it should come from. ' +
        (corpus.judge ? 'A language model does the reading and can be wrong, so look at the flagged ones yourself.'
          : 'It compares words, not meaning, so read the flagged ones yourself.')),
      input, h('button', {}, 'Check')),
    results);
  render();
  if (!draft && corpus.example) { input.value = draft = corpus.example.answer; run(); }
}

// ---- routing

async function route() {
  const [, page, ...rest] = location.hash.split('/');
  const argument = decodeURIComponent(rest.join('/'));
  $('q').value = page === 'search' ? argument : '';
  try {
    if (page === 'search' && argument) await searchPage(argument);
    else if (page === 'name') await namePage(argument);
    else if (page === 'page') await docPage(decodeURIComponent(rest[0]), Number(rest[1]));
    else if (page === 'check') { await get('/api/version'); checkPage(); }
    else { await get('/api/version'); indexPage(); }
  } catch (error) {
    show('Error', h('p', {}, error.answered ? error.message : 'The server did not answer. Is graph-rag still running?'));
  }
}

$('search').addEventListener('submit', event => {
  event.preventDefault();
  const query = $('q').value.trim();
  if (query) location.hash = '#/search/' + encodeURIComponent(query);
});
addEventListener('hashchange', () => { scrollTo(0, 0); route(); });
addEventListener('keydown', event => {
  if (event.key === '/' && !/INPUT|TEXTAREA/.test(document.activeElement.tagName)) {
    event.preventDefault();
    $('q').focus();
  }
});

$('q').placeholder = 'Ask a question or type a name';
route();
