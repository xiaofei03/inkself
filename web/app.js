(() => {
'use strict';
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const dark = () => matchMedia('(prefers-color-scheme: dark)').matches;
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
  del(k) { try { localStorage.removeItem(k); } catch {} },
};
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

async function api(path, opt) {
  const r = await fetch('/api' + path, opt);
  if (!r.ok) {
    let m = r.statusText;
    try { const j = await r.json(); m = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch {}
    const e = new Error(m); e.status = r.status; throw e;
  }
  return r.json();
}
const post = (p, body) => api(p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

/* ------------------------------------------------------------ hero */
function hero() {
  const ink = $('#heroInk'), line = $('#heroLine'), nib = $('#nib');
  const rows = ['Write it once.', 'Type it forever.'];
  ink.style.clipPath = 'none';
  ink.innerHTML = rows.map(t => `<span class="ln">${t}</span>`).join('');
  const lns = $$('.ln', ink);
  const reveal = () => $$('.hero .rv').forEach(el => el.classList.add('in'));
  if (reduce) { line.classList.add('done'); nib.remove(); reveal(); return; }
  setTimeout(reveal, 5200); // in case the font never loads
  lns.forEach(l => l.style.clipPath = 'inset(-25% 100% -25% -3%)');

  // Measure where the ink actually is, column by column, so the nib can ride the letters
  // instead of gliding along a straight line.
  function inkMap(l) {
    const cs = getComputedStyle(l), fs = parseFloat(cs.fontSize);
    const c = document.createElement('canvas'), g = c.getContext('2d');
    const font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
    g.font = font;
    const m = g.measureText(l.textContent), W = Math.ceil(m.width) + 4, H = Math.ceil(fs * 1.6);
    c.width = W; c.height = H; g.font = font; g.textBaseline = 'alphabetic';
    const base = Math.round(fs * 1.15);
    g.fillText(l.textContent, 0, base);
    const px = g.getImageData(0, 0, W, H).data, top = new Float32Array(W), bot = new Float32Array(W), has = new Uint8Array(W);
    for (let x = 0; x < W; x++) {
      let t = -1, b = -1;
      for (let y = 0; y < H; y++) if (px[(y * W + x) * 4 + 3] > 90) { if (t < 0) t = y; b = y; }
      if (t >= 0) { has[x] = 1; top[x] = t - base; bot[x] = b - base; }
    }
    // pen time is spent on ink, and skips quickly over the gaps between letters and words
    const cum = new Float32Array(W + 1);
    for (let x = 0; x < W; x++) cum[x + 1] = cum[x] + (has[x] ? 1 : .18);
    // where the baseline sits inside the DOM line box
    const lh = l.getBoundingClientRect().height, asc = m.fontBoundingBoxAscent || fs * .9, desc = m.fontBoundingBoxDescent || fs * .25;
    return { W, top, bot, has, cum, fs, baseY: (lh - asc - desc) / 2 + asc };
  }
  const xAt = (M, q) => { // inverse of the cumulative ink curve
    const goal = q * M.cum[M.W]; let lo = 0, hi = M.W;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (M.cum[mid] < goal) lo = mid + 1; else hi = mid; }
    return lo;
  };

  function start() {
    const maps = lns.map(inkMap);
    const hb = line.getBoundingClientRect();
    const boxes = lns.map(l => { const r = l.getBoundingClientRect(); return { x: r.left - hb.left, y: r.top - hb.top }; });
    const durs = maps.map(M => 1500 + M.cum[M.W] / M.fs * 260), gap = 260;
    const total = durs[0] + gap + durs[1];
    // an <svg> has no offsetWidth, so measure it; the nib tip is at (6, 42) of its 48-unit box
    const { width: nw, height: nh } = nib.getBoundingClientRect();
    let lastY = null;
    const t0 = performance.now() + 300;
    function frame(now) {
      const el = Math.max(0, now - t0);
      let k = 0, q = el / durs[0];
      if (el > durs[0]) { k = 1; q = Math.max(0, (el - durs[0] - gap) / durs[1]); }
      q = Math.min(1, q);
      const M = maps[k], x = xAt(M, q);
      lns.forEach((l, i) => {
        const shown = i < k ? M.W + 99 : i > k ? 0 : x;
        l.style.clipPath = i < k ? '' : `inset(-25% calc(100% - ${shown + 2}px) -25% -3%)`;
      });
      // inside a letter the tip scribbles between its top and bottom edge; between letters it lifts
      let ty;
      const xi = Math.min(M.W - 1, x);
      if (M.has[xi]) {
        const ph = (x / (M.fs * .085)) * Math.PI;
        ty = M.top[xi] + (M.bot[xi] - M.top[xi]) * (.5 + .5 * Math.sin(ph));
      } else ty = -M.fs * .42;
      ty = lastY == null ? ty : lastY + (ty - lastY) * .45; lastY = ty;
      const X = boxes[k].x + x, Y = boxes[k].y + M.baseY + ty;
      const lift = M.has[xi] ? 0 : -6;
      nib.style.opacity = el > 0 && el < total ? 1 : 0;
      nib.style.transform = `translate(${X - nw * 6 / 48}px, ${Y - nh * 42 / 48 + lift}px) rotate(${(M.has[xi] ? -4 : 4) + Math.sin(now / 90) * 3}deg)`;
      if (el > total * .78) reveal();
      if (el < total + 80) requestAnimationFrame(frame);
      else { line.classList.add('done'); lns.forEach(l => l.style.clipPath = ''); nib.style.opacity = 0; reveal(); }
    }
    requestAnimationFrame(frame);
  }
  document.fonts.load('40px DemoHand').then(start, start);
}
function compare() {
  const text = 'little letters, all alike';
  $('#cmpFixed').textContent = text;
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - .5;
  // letters start identical, then settle into their own shapes when the strip comes into view
  $('#cmpRot').innerHTML = [...text].map((c, k) => c === ' ' ? ' ' :
    `<span style="--k:${k};--t:translateY(${(rnd() * 5).toFixed(1)}px) rotate(${(rnd() * 8).toFixed(1)}deg) scale(${(1 + rnd() * .12).toFixed(3)})">${esc(c)}</span>`).join('');
  const cmp = $('.compare');
  if (reduce) return cmp.classList.add('in');
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { setTimeout(() => cmp.classList.add('in'), 900); io.disconnect(); }
  }), { threshold: .6 });
  io.observe(cmp);
  heroLife();
}

/* the specimen sheet keeps re-inking: every few seconds the variant letters re-roll,
   and the sheets lean slightly toward the pointer */
function heroLife() {
  const vr = $('.var-row');
  vr.innerHTML = '<span><i>a</i></span>'.repeat(4);
  const roll = () => `translateY(${(Math.random() * 6 - 3).toFixed(1)}px) rotate(${(Math.random() * 14 - 7).toFixed(1)}deg) scale(${(.9 + Math.random() * .2).toFixed(3)}) skewX(${(Math.random() * 10 - 5).toFixed(1)}deg)`;
  const glyphs = $$('i', vr);
  const reroll = () => {
    glyphs.forEach((g, k) => setTimeout(() => g.style.setProperty('--t', roll()), k * 120));
    $$('#cmpRot span').forEach(sp => sp.style.setProperty('--t', `translateY(${(Math.random() * 5 - 2.5).toFixed(1)}px) rotate(${(Math.random() * 8 - 4).toFixed(1)}deg) scale(${(.94 + Math.random() * .12).toFixed(3)})`));
  };
  reroll();
  if (reduce) return;
  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe($('.hero'));
  setInterval(() => { if (visible && !document.hidden) reroll(); }, 3200);
  const art = $('#heroArt');
  $('.hero').addEventListener('pointermove', e => {
    const r = art.getBoundingClientRect();
    const x = (e.clientX - (r.left + r.width / 2)) / innerWidth, y = (e.clientY - (r.top + r.height / 2)) / innerHeight;
    art.style.setProperty('--ry', (x * 10).toFixed(2) + 'deg'); art.style.setProperty('--rx', (-y * 8).toFixed(2) + 'deg');
  });
  $('.hero').addEventListener('pointerleave', () => { art.style.setProperty('--ry', '0deg'); art.style.setProperty('--rx', '0deg'); });
}

/* small ink burst where a primary button is pressed */
function spark(e) {
  if (reduce || !e.clientX) return;
  const s = document.createElement('span'); s.className = 'spark';
  s.style.left = e.clientX + 'px'; s.style.top = e.clientY + 'px';
  s.innerHTML = Array.from({ length: 8 }, (_, k) => `<i style="--a:${k * 45 + 22}deg"></i>`).join('');
  document.body.append(s); setTimeout(() => s.remove(), 650);
}

/* ------------------------------------------------------------ state */
let job = null, S = null, tplV = 2, tplS = 1, gridPages = 0;
const flags = { shown: new Set(), built: 0 };

async function ensureJob() {
  const id = store.get('hf_job');
  if (id) { try { return S = await api('/jobs/' + id); } catch {} }
  S = await api('/jobs', { method: 'POST' });
  store.set('hf_job', S.id);
  return S;
}

/* ------------------------------------------------------------ segmented controls */
function seg(el, init, cb) {
  const pill = $('.pill', el), btns = $$('button', el);
  const place = () => {
    const b = btns.find(b => b.getAttribute('aria-pressed') === 'true');
    if (!b) return;
    pill.style.width = b.offsetWidth + 'px'; pill.style.transform = `translateX(${b.offsetLeft - 3}px)`;
  };
  btns.forEach(b => b.addEventListener('click', () => {
    btns.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    place(); cb(+b.dataset.v);
  }));
  btns.forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.v === init)));
  requestAnimationFrame(place); addEventListener('resize', place);
  document.fonts.ready.then(place);
}

async function templates() {
  const info = await api(`/template/info?variants=${tplV}&sentences=${tplS}`);
  gridPages = info.grid_pages;
  const g = $('#pgGrid'), s = $('#pgSent');
  g.src = `/api/template/page.png?page=0&variants=${tplV}&width=600`;
  s.src = `/api/template/page.png?page=${gridPages}&variants=${tplV}&width=600`;
  s.closest('figure').hidden = tplS === 0;
  $('#dlTpl').href = `/api/template.pdf?variants=${tplV}&sentences=${tplS}`;
  $('#tplTotal').textContent = `共 ${info.total} 页，A4 双面不需要`;
}

/* ------------------------------------------------------------ upload */
function note(host, html, err) {
  const el = typeof host === 'string' ? $(host) : host;
  el.innerHTML = html ? `<p class="note${err ? ' err' : ''}" role="${err ? 'alert' : 'status'}">${html}</p>` : '';
}
function addScan(file) {
  const d = document.createElement('div'); d.className = 'scan';
  if (file.type.startsWith('image/') && !/heic/i.test(file.type)) {
    const u = URL.createObjectURL(file); const i = new Image(); i.alt = ''; i.src = u; d.append(i);
    i.onload = () => URL.revokeObjectURL(u);
  } else d.style.background = 'var(--paper-2)';
  $('#scans').append(d); return d;
}
async function uploadTemplate(files) {
  if (!files.length) return;
  note('#msg1', '');
  const marks = files.map(addScan);
  const fd = new FormData(); files.forEach(f => fd.append('files', f));
  try {
    const r = await api(`/jobs/${job}/template`, { method: 'POST', body: fd });
    marks.forEach(m => m.classList.add('done'));
    S = r; render();
    const L = r.last, bits = [`读到 <b>${L.glyphs}</b> 个字形`];
    if (L.sentence_pages?.length) bits.push(`${L.sentence_pages.length} 页句子`);
    let h = bits.join('，') + '。';
    if (L.errors?.length) h += ' ' + L.errors.map(esc).join('；');
    note('#msg1', h);
    $('#s2').scrollIntoView({ behavior: reduce ? 'auto' : 'smooth' });
    scheduleBuild(200);
  } catch (e) {
    marks.forEach(m => m.remove());
    note('#msg1', esc(e.message) + ' 请确认四个角的方块都拍进来了，光线均匀，再试一次。', true);
  }
}
async function uploadFree(file) {
  if (!file) return;
  const tr = $('#transcript').value.trim();
  if (!tr) return note('#msg1', '先在文字框里填上你写的内容。', true);
  $('#freeName').textContent = file.name;
  const fd = new FormData(); fd.append('file', file); fd.append('transcript', tr);
  try {
    const r = await api(`/jobs/${job}/freeform`, { method: 'POST', body: fd });
    S = r; render();
    note('#msg1', `读到 <b>${r.last.glyphs}</b> 个字形，匹配 ${r.last.lines} 行；${r.last.skipped_joined} 个连笔字符被跳过。`);
    scheduleBuild(200);
  } catch (e) { note('#msg1', esc(e.message), true); }
}

/* ------------------------------------------------------------ step 2 */
const glyphUrl = (sid, extra = '') => `/api/jobs/${job}/glyph/${sid}.png?cell=1&ink=${dark() ? 'light' : 'dark'}&v=${S.rev}${extra}`;

function renderBoard() {
  const b = $('#board');
  if (!b.children.length) {
    b.innerHTML = S.chars.map((c, k) => `<button class="cellb miss" style="--i:${k}" data-c="${esc(c)}" aria-label="字符 ${esc(c)}"><span class="big">${esc(c)}</span></button>`).join('');
  }
  const blank = !S.total;
  b.classList.toggle('blank', blank); b.parentElement.classList.toggle('blank', blank);
  let i = 0;
  $$('.cellb', b).forEach(el => {
    const c = el.dataset.c, p = S.per_char[c];
    if (p && p.enabled > 0 && p.thumb) {
      const key = c + p.thumb + S.rev;
      if (el.dataset.k === key) return;
      const fresh = !flags.shown.has(c);
      el.dataset.k = key; el.className = 'cellb' + (fresh && !reduce ? ' stamp' : '');
      el.style.setProperty('--i', i++);
      el.innerHTML = `<span class="chr">${esc(c)}</span><img alt="" src="${glyphUrl(p.thumb)}">` + (p.enabled > 1 ? `<span class="n">${p.enabled}</span>` : '');
      flags.shown.add(c);
    } else if (el.dataset.k) {
      delete el.dataset.k; flags.shown.delete(c);
      el.className = 'cellb miss'; el.innerHTML = `<span class="big">${esc(c)}</span>`;
    }
  });
}
function countTo(el, to) {
  const from = +el.dataset.v || 0; el.dataset.v = to;
  const set = n => el.firstChild.nodeValue = n;
  if (reduce || from === to) return set(to);
  const t0 = performance.now(), d = 700;
  (function f(n) { const p = Math.min(1, (n - t0) / d); set(Math.round(from + (to - from) * (1 - Math.pow(1 - p, 3)))); if (p < 1) requestAnimationFrame(f); })(t0);
}
const METERS = {
  letter_gap: ['字母间距', 0, 1.2, .1, .45, v => v.toFixed(2)],
  word_gap: ['单词间距', 0, 2, .45, .9, v => v.toFixed(2)],
  slant: ['倾斜', -25, 25, -4, 12, v => v.toFixed(0) + '°'],
  cap_ratio: ['大写高度', 1, 3, 1.5, 2.1, v => v.toFixed(2) + '×'],
  baseline_jitter: ['基线起伏', 0, .2, .02, .08, v => v.toFixed(2)],
  size_jitter: ['大小起伏', 0, .3, .04, .14, v => v.toFixed(2)],
};
function renderProfile() {
  const host = $('#prof');
  if (!S.profile?.length) {
    host.innerHTML = '<p class="empty">还没有句子样本。上传句子页（或自由书写页）后，这里会显示你的字距、大小和倾斜。</p>';
    return;
  }
  const by = Object.fromEntries(S.profile.map(p => [p.key, p.value]));
  host.innerHTML = Object.entries(METERS).filter(([k]) => by[k] != null).map(([k, [lab, lo, hi, a, b, f]]) => {
    const pos = x => Math.max(0, Math.min(100, (x - lo) / (hi - lo) * 100));
    return `<div class="meter"><span class="k">${lab}</span><div class="track" title="灰色区域是常见范围"><span class="typ" style="left:${pos(a)}%;width:${pos(b) - pos(a)}%"></span><span class="you" style="left:0" data-to="${pos(by[k])}"></span></div><span class="v">${f(by[k])}</span></div>`;
  }).join('') + `<p class="summary">${summarize(by)}</p>`;
  requestAnimationFrame(() => requestAnimationFrame(() => $$('.you', host).forEach(y => y.style.left = y.dataset.to + '%')));
}
function summarize(by) {
  const p = [];
  if (by.letter_gap != null) p.push(by.letter_gap < .2 ? '你写得很紧凑' : by.letter_gap > .45 ? '你的字母之间留得比较松' : '你的字距适中');
  if (by.slant != null) p.push(Math.abs(by.slant) < 3 ? '字基本是直立的' : by.slant > 0 ? '字向右倾斜' : '字向左倾斜');
  if (by.cap_ratio != null) p.push(`大写字母约为小写的 ${by.cap_ratio.toFixed(1)} 倍高`);
  return p.join('，') + '。';
}
function renderNotes() {
  const bits = [];
  const nScr = (S.scribbles || []).length;
  if (nScr) bits.push(`有 <b>${nScr}</b> 处写错后涂改的笔迹已单独放到一边，不会当成正常字形。<button class="link" type="button" id="seeScr">查看</button>`);
  if (S.suspect) bits.push(`有 <b>${S.suspect}</b> 个从句子里切出的字形看起来像别的字，已自动忽略。`);
  const weak = (S.text_sources || []).filter(s => s.weak);
  if (weak.length) bits.push('有句子页写得太紧、字母连在一起，只用来测量单词间距。下次可以写松一点。');
  if (S.missing.length && S.total) bits.push(`还缺：<b>${S.missing.map(esc).join(' ')}</b>。缺的字会用系统字体代替，补写后重新上传即可。`);
  $('#notes2').innerHTML = bits.map(b => `<p class="note">${b}</p>`).join('');
}

/* drawer */
let dChar = null, lastFocus = null;
async function openDrawer(c) {
  dChar = c; lastFocus = document.activeElement;
  $('#dTitle').textContent = c;
  $('#dHint').textContent = '点击一个写法可以停用或恢复它。';
  $('#dGl').innerHTML = '';
  $('#drawer').classList.add('on'); $('#dBg').classList.add('on'); $('#drawer').setAttribute('aria-hidden', 'false');
  $('#dX').focus();
  await fillDrawer();
}
const srcName = g => g.source === 'template' ? '格子页' : g.source.startsWith('sent') ? '句子页' : '自由书写';
async function openScribbles() {
  dChar = '\u0000'; lastFocus = document.activeElement;
  $('#dTitle').textContent = '涂改';
  $('#dHint').textContent = '这些是写错后涂掉的笔迹，已从字体里拿掉。如果哪一个其实是正常的字，点它就能恢复。打开“加入涂改效果”后，字体会偶尔用它们制造一处笔误。';
  $('#dGl').innerHTML = '';
  $('#drawer').classList.add('on'); $('#dBg').classList.add('on'); $('#drawer').setAttribute('aria-hidden', 'false');
  $('#dX').focus();
  await fillDrawer();
}
async function fillDrawer() {
  if (dChar == null) return;
  if (dChar === '\u0000') {
    const list = S.scribbles || [];
    $('#dGl').innerHTML = list.length ? list.map((g, i) => `<button style="--i:${i}" class="g scr" data-sid="${g.sid}" data-scr="1"><img alt="" src="${glyphUrl(g.sid)}"><small>${srcName(g)}${g.char ? ' · 写在 “' + esc(g.char) + '” 处' : ''}</small></button>`).join('')
      : '<p class="empty">没有找到涂改。</p>';
    return;
  }
  const r = await api(`/jobs/${job}/glyphs/${dChar.codePointAt(0)}`);
  if (!r.glyphs.length) { $('#dGl').innerHTML = '<p class="empty">这个字符还没有样本。</p>'; return; }
  $('#dGl').innerHTML = r.glyphs.map((g, i) => g.scribble
    ? `<button style="--i:${i}" class="g scr" data-sid="${g.sid}" data-scr="1"><img alt="" src="${glyphUrl(g.sid)}"><small>${srcName(g)}</small></button>`
    : `<button style="--i:${i}" class="g${g.enabled ? '' : ' off'}${g.suspect ? ' sus' : ''}${g.clipped ? ' clip' : ''}" data-sid="${g.sid}" ${g.suspect ? 'disabled' : ''} aria-pressed="${g.enabled}"><img alt="" src="${glyphUrl(g.sid)}"><small>${srcName(g)}${g.clipped ? ' · 笔画超出格子' : ''}</small></button>`).join('');
}
function closeDrawer() {
  $('#drawer').classList.remove('on'); $('#dBg').classList.remove('on'); $('#drawer').setAttribute('aria-hidden', 'true');
  dChar = null; lastFocus?.focus?.();
}

/* ------------------------------------------------------------ rail / locks */
function renderRail() {
  const unlocked2 = S.total > 0, unlocked3 = S.covered > 0;
  $('#s2').dataset.locked = String(!unlocked2); $('#s3').dataset.locked = String(!unlocked3);
  const done = { s1: S.total > 0, s2: S.covered > 0, s3: !!S.built };
  $$('.rail li').forEach(li => li.classList.toggle('done', done[li.dataset.s]));
  const n = Object.values(done).filter(Boolean).length;
  $('#railFill').style.height = `calc((100% - 28px) * ${n / 3})`;
}
function spy() {
  const lis = Object.fromEntries($$('.rail li').map(l => [l.dataset.s, l]));
  const steps = $$('.step');
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) e.target.classList.add('seen'); }), { threshold: .25 });
  steps.forEach(s => io.observe(s));
  // the active dot is whichever step holds the middle of the screen
  const mark = () => {
    const mid = innerHeight / 2;
    const cur = steps.find(s => { const r = s.getBoundingClientRect(); return r.top <= mid && r.bottom > mid; });
    Object.entries(lis).forEach(([k, l]) => l.classList.toggle('on', !!cur && k === cur.id));
  };
  addEventListener('scroll', mark, { passive: true }); addEventListener('resize', mark); mark();
  // the floating rail only appears once the hero has scrolled away
  new IntersectionObserver(([e]) => document.body.classList.toggle('past-hero', !e.isIntersecting), { threshold: .35 }).observe($('.hero'));
}

/* ------------------------------------------------------------ step 3 */
let buildTimer = 0, building = false, again = false, face = null;
const params = () => ({
  family: $('#family').value.trim() || 'My Handwriting',
  variants: +$('#rVar').value,
  variation: $('#cAuto').checked ? 'auto' : +$('#rVary').value / 100,
  weight: +$('#rW').value / 100,
  spacing: +$('#rSp').value / 100,
  baseline_snap: +$('#rBs').value / 100,
  use_profile: $('#cProf').checked,
  rotate: $('#cRot').checked,
  kerning: $('#cKern').checked,
  scribble: $('#cScr').checked,
  scribble_rate: +$('#rScr').value / 1000,
});
function scheduleBuild(ms = 550) {
  clearTimeout(buildTimer);
  if (!S || !S.enabled) return;
  buildTimer = setTimeout(runBuild, ms);
}
async function runBuild() {
  if (building) { again = true; return; }
  building = true; $('#busy').classList.add('on'); $('#page').classList.add('working'); note('#msg3', '');
  try {
    S = await post(`/jobs/${job}/build`, params());
    await loadFace();
    renderBuilt();
  } catch (e) {
    note('#msg3', esc(e.message), true);
  } finally {
    building = false; $('#busy').classList.remove('on'); $('#page').classList.remove('working');
    if (again) { again = false; runBuild(); }
  }
}
async function loadFace() {
  const name = 'HF' + (++flags.built);
  const f = new FontFace(name, `url(/api/jobs/${job}/font.woff2?v=${Date.now()})`);
  await f.load(); document.fonts.add(f);
  const old = face; face = name;
  const ed = $('#ed');
  if (!reduce && old) { ed.classList.add('swap'); await new Promise(r => setTimeout(r, 160)); }
  ed.style.fontFamily = `"${name}", var(--hand)`;
  ed.style.fontFeatureSettings = '"calt" 1, "kern" 1';
  requestAnimationFrame(() => ed.classList.remove('swap'));
}
function renderBuilt() {
  const r = S.built; if (!r) return;
  $('#dlTtf').href = `/api/jobs/${job}/font.ttf`; $('#dlTtf').removeAttribute('aria-disabled');
  $('#dlWoff').href = `/api/jobs/${job}/font.woff2`; $('#dlWoff').removeAttribute('aria-disabled');
  const kb = n => (n / 1024).toFixed(0) + ' KB';
  const a = r.applied || {};
  $('#facts').innerHTML = [
    `<li><b>${r.characters}</b> 个字符</li>`,
    `<li><b>${r.variants}</b> 种写法轮换</li>`,
    `<li><b>${r.real_total}</b> 个真实字形 + ${r.synthetic_total} 个衍生</li>`,
    `<li><b>${r.kern_pairs}</b> 组字对微调</li>`,
    a.profile ? `<li class="hi"><b>已按你的字距与大小排版</b></li>` : '',
    `<li>TTF ${kb(r.sizes.ttf)} · WOFF2 ${kb(r.sizes.woff2)}</li>`,
  ].join('');
  const sc = r.scribble || {};
  $('#scrNote').textContent = !$('#cScr').checked ? '' : sc.on
    ? (sc.synthetic ? '没找到你的涂改笔迹，先用你的笔画粗细画了一个。' : `用了你的 ${sc.marks} 处涂改笔迹，大约每 ${Math.round(1 / Math.max(sc.expected_rate, 1e-3))} 个字母出现一次。`)
    : sc.reason === 'needs_rotation' ? '需要打开“自动轮换变体”，变体数量至少 2。' : '';
  if (r.missing?.length) note('#msg3', `缺少 ${r.missing.map(esc).join(' ')}，这些字符会用系统字体显示。`);
  specimen();
}
let specChar = 'a';
function specimen() {
  const r = S.built; if (!r) return;
  $('#spec').classList.remove('pending');
  const have = Object.keys(r.per_char).filter(c => /\S/.test(c));
  if (!have.includes(specChar)) specChar = have[0];
  const pick = ['a', 'e', 'g', 'k', 'R', 'S', 't', 'y', '&', '5'].filter(c => have.includes(c));
  $('#chips').innerHTML = pick.map(c => `<button class="chip" aria-pressed="${c === specChar}" data-c="${esc(c)}">${esc(c)}</button>`).join('');
  const n = r.per_char[specChar] ? Math.min(r.variants, 8) : 0;
  $('#vars').innerHTML = Array.from({ length: n }, (_, k) => {
    const ss = 'ss' + String(k + 1).padStart(2, '0');
    return `<figure class="vcell" style="--i:${k}"><div style="font-family:'${face}',var(--hand);font-feature-settings:'${ss}' 1,'calt' 0">${esc(specChar)}</div><figcaption>${ss}</figcaption></figure>`;
  }).join('');
}

/* ------------------------------------------------------------ render */
function render() {
  if (!S) return;
  renderBoard(); renderNotes(); renderProfile(); renderRail();
  countTo($('#covBig'), S.covered);
  $('#covFill').style.setProperty('--p', S.wanted ? Math.min(1, S.covered / S.wanted) : 0);
  $('#covTxt').innerHTML = S.total ? `个字符已收齐（共需 ${S.wanted} 个），一共 <span class="hl">${S.enabled}</span> 个可用字形` : '还没有上传样本';
}

/* ------------------------------------------------------------ wiring */
function wire() {
  const drop = $('#drop');
  drop.addEventListener('pointermove', e => {
    const r = drop.getBoundingClientRect();
    drop.style.setProperty('--mx', e.clientX - r.left + 'px'); drop.style.setProperty('--my', e.clientY - r.top + 'px');
  });
  document.addEventListener('click', e => { if (e.target.closest('.btn.hi, .btn.ink, #dlWoff')) spark(e); });
  ['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('on'); }));
  ['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('on'); }));
  drop.addEventListener('drop', e => uploadTemplate([...e.dataTransfer.files]));
  $('#file').addEventListener('change', e => { uploadTemplate([...e.target.files]); e.target.value = ''; });
  $('#fileFree').addEventListener('change', e => { uploadFree(e.target.files[0]); e.target.value = ''; });

  $('#notes2').addEventListener('click', e => { if (e.target.closest('#seeScr')) openScribbles(); });
  $('#board').addEventListener('click', e => { const b = e.target.closest('.cellb'); if (b && S?.total) openDrawer(b.dataset.c); });
  $('#dGl').addEventListener('click', async e => {
    const g = e.target.closest('.g'); if (!g || g.disabled) return;
    if (g.dataset.scr) S = await post(`/jobs/${job}/scribble`, { sid: g.dataset.sid, scribble: false });
    else S = await post(`/jobs/${job}/toggle`, { sid: g.dataset.sid, enabled: g.classList.contains('off') });
    await fillDrawer(); render(); scheduleBuild(900);
  });
  $('#dX').addEventListener('click', closeDrawer); $('#dBg').addEventListener('click', closeDrawer);
  addEventListener('keydown', e => { if (e.key === 'Escape' && dChar != null) closeDrawer(); });

  const bind = (id, out, fmt) => $(id).addEventListener('input', () => { $(out).textContent = fmt(+$(id).value); scheduleBuild(); });
  bind('#rVar', '#oVar', v => v);
  bind('#rW', '#oW', v => v > 0 ? '+' + v : String(v));
  bind('#rSp', '#oSp', v => (v / 100).toFixed(2) + '×');
  bind('#rBs', '#oBs', v => v + '%');
  $('#rVary').addEventListener('input', () => { $('#cAuto').checked = false; syncVary(); scheduleBuild(); });
  $('#cAuto').addEventListener('change', () => { syncVary(); scheduleBuild(); });
  function syncVary() { $('#oVary').textContent = $('#cAuto').checked ? '自动' : ($('#rVary').value / 100).toFixed(2); }
  $('#cScr').addEventListener('change', () => { $('#scrRng').hidden = !$('#cScr').checked; scheduleBuild(200); });
  bind('#rScr', '#oScr', v => (v / 10).toFixed(1) + '%');
  ['#cProf', '#cRot', '#cKern'].forEach(i => $(i).addEventListener('change', () => scheduleBuild(200)));
  $('#family').addEventListener('input', () => scheduleBuild(900));

  const page = $('#page'), ed = $('#ed');
  const DEF = ed.textContent;
  ed.addEventListener('input', () => page.classList.toggle('empty', !ed.textContent.trim()));
  ed.addEventListener('paste', e => { e.preventDefault(); document.execCommand('insertText', false, (e.clipboardData || window.clipboardData).getData('text/plain')); });
  $('#rFs').addEventListener('input', e => { page.style.setProperty('--fs', e.target.value + 'px'); page.style.setProperty('--lh', Math.round(e.target.value * 1.5) + 'px'); });
  $('#reset').addEventListener('click', () => { ed.textContent = DEF; page.classList.remove('empty'); });
  page.classList.toggle('empty', !ed.textContent.trim());

  $('#chips').addEventListener('click', e => { const c = e.target.closest('.chip'); if (c) { specChar = c.dataset.c; specimen(); } });

  seg($('#segVar'), tplV, v => { tplV = v; templates(); });
  seg($('#segSent'), tplS, v => { tplS = v; templates(); });
  $('#start').addEventListener('click', e => { e.preventDefault(); $('#s1').scrollIntoView({ behavior: reduce ? 'auto' : 'smooth' }); });
}

/* ------------------------------------------------------------ boot */
(async function () {
  hero(); compare(); wire(); spy();
  try {
    const [p] = await Promise.all([api('/prompt'), ensureJob()]);
    job = S.id;
    $('#transcript').value = p.lines.join('\n');
    await templates();
    render();
    if (S.built) { try { await loadFace(); renderBuilt(); } catch {} }
    else if (S.enabled) scheduleBuild(300);
  } catch (e) {
    note('#msg1', '服务暂时连不上：' + esc(e.message), true);
  }
})();
})();
