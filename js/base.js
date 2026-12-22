'use strict';
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const html = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids);
  return e;
};

/* address of a file of this page, or of its embedded copy in the single-file version */
const asset = path => window.EMBEDDED ? EMBEDDED(path) : path;

/* ---------- paper links ---------- */
const arxiv = document.body.dataset.arxiv;
for (const a of $$('[data-paper]')) {
  if (arxiv) a.href = 'https://arxiv.org/abs/' + arxiv;
  else { a.textContent = 'arXiv soon'; a.classList.add('soon'); a.setAttribute('aria-disabled', 'true'); }
}

/* ---------- tabs ---------- */
function tabs(root, items, select) {
  const buttons = items.map(([key, label], i) => {
    const b = html('button', { type: 'button', role: 'tab', 'aria-selected': i === 0, tabindex: i ? -1 : 0 }, label);
    b.onclick = () => {
      buttons.forEach(o => { o.setAttribute('aria-selected', o === b); o.tabIndex = o === b ? 0 : -1; });
      root.scrollTo({ left: b.offsetLeft - (root.clientWidth - b.offsetWidth) / 2, behavior: 'smooth' });
      select(key);
    };
    b.onkeydown = e => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (step) { const next = buttons[(i + step + buttons.length) % buttons.length]; next.focus(); next.click(); }
    };
    return b;
  });
  root.append(...buttons);
}

/* ---------- videos: load near the viewport, play while visible ---------- */
const players = {};
for (const box of $$('[data-player]')) {
  const videos = $$('video', box), [lead, follow] = videos, toggle = $('.toggle', box), full = $('.full', box);
  let wanted = !calm, visible = false;
  const play = () => videos.forEach(v => v.play().catch(() => {}));
  const pause = () => videos.forEach(v => v.pause());
  const show = () => { box.classList.toggle('playing', !lead.paused); toggle.setAttribute('aria-label', lead.paused ? 'Play' : 'Pause'); };
  players[box.classList[0]] = { video: lead, start: () => { wanted = true; play(); } };
  lead.addEventListener('play', show);
  lead.addEventListener('pause', show);
  toggle.onclick = () => { wanted = lead.paused; wanted ? play() : pause(); };
  if (full) full.onclick = () => (lead.requestFullscreen ? lead.requestFullscreen() : lead.webkitEnterFullscreen && lead.webkitEnterFullscreen());
  if (follow) { // both videos of a pair show the same frame
    lead.addEventListener('timeupdate', () => {
      const gap = lead.currentTime - follow.currentTime;
      if (Math.abs(gap) > .5) follow.currentTime = lead.currentTime;
      else follow.playbackRate = 1 + clamp(2 * gap, -.25, .25);
    });
    lead.addEventListener('ended', () => { videos.forEach(v => { v.currentTime = 0; }); if (wanted && visible) play(); });
  }
  new IntersectionObserver(([e], o) => { if (e.isIntersecting) { videos.forEach(v => { v.preload = 'auto'; }); o.disconnect(); } }, { rootMargin: '500px' }).observe(box);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; visible && wanted ? play() : pause(); }, { threshold: .25 }).observe(box);
}

/* ---------- citation ---------- */
$('#copy').onclick = async e => {
  const text = $('#bibtex').textContent, b = e.currentTarget;
  try { await navigator.clipboard.writeText(text); b.textContent = 'Copied'; }
  catch { getSelection().selectAllChildren($('#bibtex')); b.textContent = 'Selected'; }
  setTimeout(() => { b.textContent = 'Copy'; }, 1800);
};
