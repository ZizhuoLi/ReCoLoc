'use strict';
/* ---------- the four steps of the method film ---------- */
{
  const starts = [0, 6.55, 11.75, 16.2, 30], { video, start } = players.method, steps = $$('.stepper li button'), clip = video.closest('.clip');
  let shown = -1;
  const update = () => {
    const t = video.currentTime;
    let i = 3;
    while (i > 0 && t < starts[i] - .02) i--;
    if (i !== shown) { steps.forEach((b, j) => b.setAttribute('aria-current', j === i ? 'step' : 'false')); shown = i; }
    steps.forEach((b, j) => $('i', b).style.setProperty('--p', clamp((t - starts[j]) / (starts[j + 1] - starts[j]), 0, 1)));
  };
  const follow = () => { update(); if (!video.paused) requestAnimationFrame(follow); };
  video.addEventListener('play', follow);
  video.addEventListener('seeked', update);
  steps.forEach((b, i) => {
    b.onclick = () => {
      clip.scrollIntoView({ block: 'nearest', behavior: calm ? 'auto' : 'smooth' }); // on phones the film may be off screen
      const go = () => { video.currentTime = starts[i] + .03; start(); };
      if (video.readyState) go();
      else { video.preload = 'auto'; video.addEventListener('loadedmetadata', go, { once: true }); video.load(); }
    };
  });
  update();
}

/* ---------- results ---------- */
const SETS = {
  '7scenes': { name: '7-Scenes', strict: '1 cm, 1°', cols: ['5 cm, 5°', '2 cm, 2°', '1 cm, 1°'] },
  '12scenes': { name: '12-Scenes', strict: '1 cm, 1°', cols: ['5 cm, 5°', '2 cm, 2°', '1 cm, 1°'] },
  cambridge: { name: 'Cambridge Landmarks', strict: '15 cm, 5°', cols: ['50 cm, 5°', '15 cm, 5°'] },
};
const ours = name => name.includes('ReCoLoc'), digits = v => v === null ? '-' : v.toFixed(1);
{
  const board = $('#board'), tip = html('div', { class: 'tip', role: 'status' });
  for (const [key, set] of Object.entries(SETS)) {
    const rows = RESULTS[key].filter(m => m.recall.at(-1) !== null), best = Math.max(...rows.map(m => m.recall.at(-1)));
    const list = html('div', { class: 'rows', role: 'list' });
    for (const name of METHODS) {
      if (!(name in ERRORS[key]) || Object.keys(SETS).every(k => !RESULTS[k].some(r => r.name === name && r.recall.at(-1) !== null))) continue;
      const m = rows.find(r => r.name === name);
      if (!m) { list.append(html('div', { class: 'row none', role: 'listitem' }, html('span', { class: 'name' }, name), html('span', {}, 'not reported'))); continue; }
      const v = m.recall.at(-1), row = html('div', { class: 'row' + (ours(name) ? ' ours' : '') + (v === best ? ' best' : ''), role: 'listitem' },
        html('span', { class: 'name' }, name), html('span', { class: 'track' }, html('i', { style: `--v:${v}%` })), html('span', { class: 'value' }, v.toFixed(1)));
      const show = () => {
        tip.replaceChildren(html('b', {}, name), ...set.cols.map((c, i) => html('small', {}, `within ${c}: ${m.recall[i] === null ? 'not reported' : m.recall[i].toFixed(1) + '%'}`)), html('small', {}, `median error: ${m.error.replace('/', ' cm, ')}°`));
        const r = row.getBoundingClientRect(), b = board.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
        tip.style.left = clamp(r.left - b.left + r.width / 2 - w / 2, 0, b.width - w) + 'px';
        tip.style.top = (r.top - h < 90 ? r.bottom - b.top + 8 : r.top - b.top - h - 8) + 'px';
        tip.classList.add('on');
      }, hide = () => tip.classList.remove('on');
      row.addEventListener('pointerenter', show); row.addEventListener('pointerleave', hide);
      list.append(row);
    }
    board.append(html('div', { class: 'set' }, html('h3', {}, set.name), html('p', {}, `within ${set.strict}`), list));
  }
  board.append(tip);
  new IntersectionObserver(([e], o) => { if (e.isIntersecting) { board.classList.add('grown'); o.disconnect(); } }, { threshold: .15 }).observe(board);

  const cell = v => html('td', {}, v), group = Object.values(SETS), top = {};
  for (const k in SETS) top[k] = SETS[k].cols.map((_, i) => Math.max(...RESULTS[k].map(m => m.recall[i] ?? 0)));
  const line = name => html('tr', ours(name) ? { class: 'ours' } : {}, html('th', { scope: 'row' }, name), ...Object.keys(SETS).flatMap(k => {
    const m = RESULTS[k].find(r => r.name === name), first = cell(ERRORS[k][name] || '-');
    first.className = 'first';
    return [first, ...SETS[k].cols.map((_, i) => {
      const v = m ? m.recall[i] : null, c = cell(digits(v));
      if (v !== null && v === top[k][i]) c.className = 'top';
      return c;
    })];
  }));
  $('#tables').append(
    html('div', { class: 'scroll', tabindex: 0, role: 'region', 'aria-label': 'All errors and recalls' }, html('table', {},
      html('thead', {},
        html('tr', {}, html('th', { rowspan: 2, scope: 'col' }, 'Method'), ...group.map(s => html('th', { class: 'first', colspan: s.cols.length + 1, scope: 'colgroup' }, s.name))),
        html('tr', {}, ...group.flatMap(s => [html('th', { scope: 'col', class: 'first' }, 'cm/°'), ...s.cols.map(c => html('th', { scope: 'col' }, c))]))),
      html('tbody', {}, ...METHODS.map(line)))),
    html('p', { class: 'note' }, 'Median translation and rotation errors, and recall (%) at each threshold, averaged over scenes. The best recall is shown in blue.'));
}

/* ---------- comparison by dragging ---------- */
function wipe(root, tabRoot, items, chosen) {
  const input = $('input', root), [below, top] = $$('img', root), set = x => root.style.setProperty('--x', x + '%');
  let touched = calm;
  input.oninput = () => { touched = true; set(input.value); };
  const choose = i => {
    const p = items[i];
    root.style.setProperty('--ar', p.w / p.h);
    for (const [img, src] of [[below, p.right], [top, p.left]]) { img.width = p.w; img.height = p.h; img.src = asset(src); }
    if (chosen) chosen(p);
  };
  tabs(tabRoot, items.map((p, i) => [i, p.label]), choose);
  choose(0);
  new IntersectionObserver(([e], o) => { // one sweep to show that the divider moves
    if (!e.isIntersecting) return;
    o.disconnect();
    const start = performance.now(), move = now => {
      if (touched) return;
      const u = clamp((now - start) / 3400, 0, 1), x = 50 + 34 * Math.sin(2 * Math.PI * u);
      input.value = x; set(x);
      if (u < 1) requestAnimationFrame(move);
    };
    if (!touched) requestAnimationFrame(move);
  }, { threshold: .6 }).observe(root);
}
wipe($('#photo-wipe'), $('#photo-tabs'), [['King’s College', 1600, 879], ['Old Hospital', 1600, 879], ['St Mary’s Church', 1600, 879], ['Red Kitchen', 1600, 1200]]
  .map(([label, w, h], i) => ({ label, w, h, left: `media/points_${i}_center.jpg`, right: `media/points_${i}_recoloc.jpg` })));
wipe($('#pose-wipe'), $('#pose-tabs'), [
  { id: 'OldHospital', label: 'Old Hospital', w: 1440, h: 791, cm: 4.82, deg: .10 },
  { id: 'ShopFacade', label: 'Shop Facade', w: 1440, h: 791, cm: 3.62, deg: .14 },
  { id: 'apt2_living', label: 'Apt 2 Living', w: 1440, h: 1076, refined: true, cm: .51, deg: .19 },
  { id: 'chess', label: 'Chess', w: 960, h: 720, refined: true, cm: .11, deg: .03 },
].map(p => ({ ...p, left: `media/query_${p.id}.jpg`, right: `media/render_${p.id}.jpg` })), p =>
  $('#pose-error').replaceChildren('Pose error ', html('b', {}, `${p.cm.toFixed(2)} cm, ${p.deg.toFixed(2)}°`), p.refined ? ' after refinement' : ' from direct matching'));
