(() => {
const $ = id => document.getElementById(id);
const page = document.body, ghost = $('ghost');
const still = matchMedia('(prefers-reduced-motion:reduce)').matches;
const NS = 'http://www.w3.org/2000/svg';
const shape = (tag, at, into) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); into.append(e); return e; };

/* ---------- the phantom ---------- */
const bars = Array.from({ length: 11 }, (_, i) => shape('rect', { x: 194 + i * 20, width: 10, rx: 5 }, $('bars')));
const arcs = [0, 1, 2].flatMap(i => [-1, 1].map(side => ({ side, i, el: shape('path', {}, $('waves')) })));
const look = { x: 0, y: 0, tx: 0, ty: 0 };
let hearing = 0, mouth = 0, talking = false, thinking = false, blink = 0, blinkAt = 2000;

function body(t) {
  const sway = Math.sin(t / 900) * 8, feet = [];
  for (let i = 0; i <= 5; i++) feet.push([510 - i * 84 + sway * (i % 2 ? -.6 : 1), 566 + Math.sin(t / 420 + i * 1.3) * 13]);
  const [sx, sy] = feet[0];
  let d = `M120 300C120 130 200 54 300 54S480 130 480 300C480 392 ${sx - 14} ${sy - 90} ${sx} ${sy}`;
  for (let i = 0; i < 5; i++) {
    const [x0, y0] = feet[i], [x1, y1] = feet[i + 1], up = i % 2 ? -34 : 40;
    d += `C${x0 - 22} ${y0 + up} ${x1 + 22} ${y1 + up} ${x1} ${y1}`;
  }
  const [x, y] = feet[5];
  return `${d}C${x + 14} ${y - 90} 120 392 120 300Z`;
}
function draw(t) {
  $('body').setAttribute('d', body(t));
  ghost.style.transform = `translateY(${Math.sin(t / 1100) * 12}px) rotate(${Math.sin(t / 1700) * 1.6 + look.x * .1}deg)`;
  look.x += (look.tx - look.x) * .12; look.y += (look.ty - look.y) * .12;
  const up = thinking ? -26 : 0;
  if (t > blinkAt) { blink = 1; blinkAt = t + 1800 + Math.random() * 3600; }
  blink = Math.max(0, blink - .09);
  const lid = 1 - Math.sin(Math.min(1, blink) * Math.PI) * .94, wide = 1 + hearing * .16;
  for (const [id, cx] of [['eyeL', 238], ['eyeR', 362]])
    $(id).setAttribute('transform', `translate(${look.x} ${look.y + up}) translate(${cx} 258) scale(${wide} ${wide * lid}) translate(${-cx} -258)`);
  mouth += ((talking ? 10 + Math.abs(Math.sin(t / 90)) * 26 * loud : thinking ? 3 : 7) - mouth) * .4;
  $('mouth').setAttribute('ry', mouth);
  $('mouth').setAttribute('transform', `translate(${look.x * .8} ${look.y * .8 + up * .6})`);
  hearing += ((page.classList.contains('hear') ? 1 : 0) - hearing) * .15;
  bars.forEach((b, i) => {
    const h = hearing * (14 + Math.abs(Math.sin(t / 130 + i * 1.9) * Math.sin(t / 310 + i)) * 74);
    b.setAttribute('height', h); b.setAttribute('y', 452 - h / 2);
  });
  arcs.forEach(({ side, i, el }) => {
    const p = 1 - ((t / 900 + i / 3) % 1), x = 300 + side * (200 + p * 120), r = 30 + p * 60;
    el.setAttribute('d', `M${x} ${270 - r}q${side * r * .8} ${r} 0 ${r * 2}`);
    el.setAttribute('opacity', hearing * Math.sin(p * Math.PI));
  });
  const peek = document.querySelector('.look');
  peek.setAttribute('transform', `translate(${look.x} ${look.y})`);
}
addEventListener('pointermove', e => {
  const r = ghost.getBoundingClientRect();
  look.tx = Math.max(-20, Math.min(20, (e.clientX - r.left - r.width / 2) / 22));
  look.ty = Math.max(-18, Math.min(18, (e.clientY - r.top - r.height * .4) / 22));
});

/* ---------- what the keys do ---------- */
const clock = zone => new Intl.DateTimeFormat('en-US', { hour: 'numeric', minute: '2-digit', timeZone: zone }).format(new Date());
const days = () => { const n = new Date(); return Math.ceil((new Date(n.getFullYear() + 1, 0, 1) - n) / 864e5); };
const heard = [
  ['Are you a ghost?', () => ['An eidolon, technically.', 'It’s Greek for phantom.', 'So yes.']],
  ['What time is it in Tokyo?', () => [`It’s ${clock('Asia/Tokyo')} in Tokyo.`]],
  ['How long until New Year?', () => { const d = days(); return [`${d} ${d === 1 ? 'day' : 'days'}.`, 'I’ll be around.']; }]
];
const seen = ['What’s on my screen?', () => ['That’s me.', 'I’m the white one.']];
let turn = 0, run = 0;
const wait = ms => new Promise(r => setTimeout(r, still ? 0 : ms));
const cls = (name, on) => page.classList.toggle(name, on);

function hush() { run++; talking = thinking = false; cls('talk', false); }
async function speak([question, answer]) {
  const me = ++run;
  const box = $('say'), q = document.createElement('em'), a = document.createElement('span');
  q.textContent = question; box.replaceChildren(q, a);
  a.hidden = true; cls('talk', true);
  thinking = true;
  await wait(1100);
  if (me !== run) return;
  thinking = false; a.hidden = false;
  for (const sentence of answer()) {
    talking = true;
    for (let i = 1; i <= sentence.length; i++) {
      a.textContent = sentence.slice(0, i);
      await wait(42 / rate);
      if (me !== run) return;
    }
    talking = false;
    await wait(1150);
    if (me !== run) return;
  }
  await wait(1600);
  if (me === run) hush();
}
const no = () => { const s = $('stage'); s.classList.remove('no'); void s.offsetWidth; s.classList.add('no'); };
const act = {
  '[': () => { hush(); cls('hear', true); },
  ']': () => {
    if (!page.classList.contains('hear')) return no();
    cls('hear', false);
    speak(page.classList.contains('photo') ? seen : heard[turn++ % heard.length]);
  },
  p: () => {
    cls('drop', false); cls('snap', false); void page.offsetWidth; cls('snap', true);
    setTimeout(() => { blink = 1; cls('photo', true); }, 260);
    setTimeout(() => cls('snap', false), 800);
  },
  '\\': () => {
    if (!page.classList.contains('photo')) return no();
    cls('drop', true); cls('photo', false);
    setTimeout(() => cls('drop', false), 700);
  },
  "'": () => page.classList.contains('talk') ? hush() : no()
};
const press = key => {
  const b = [...document.querySelectorAll('#keys button')].find(b => b.dataset.key === key);
  b.classList.add('down'); setTimeout(() => b.classList.remove('down'), 140);
  act[key]();
};
document.querySelectorAll('#keys button').forEach(b => b.onclick = () => press(b.dataset.key));
addEventListener('keydown', e => {
  const key = e.key.toLowerCase();
  if (!act[key] || e.repeat || e.altKey || e.metaKey) return;
  // With Ctrl, as in the app. Bare keys work too, for browsers that keep Ctrl+P to themselves.
  e.preventDefault(); press(key);
});

/* ---------- speed and volume, on a line that keeps talking ---------- */
let rate = 1, loud = .7;
const line = $('line');
line.replaceChildren(...'Boooo'.split('').map(w => { const s = document.createElement('span'); s.textContent = w; return s; }));
const spans = [...line.children];
function tune() {
  const s = +$('speed').value, v = +$('volume').value;
  rate = 1 + s / 100; loud = v / 70;
  $('speed-out').textContent = (s > 0 ? '+' : '') + s + '%';
  $('volume-out').textContent = v + '%';
  // Loudness you can see
  line.style.setProperty('--loud', .12 + v / 100 * 1.05);
}
$('speed').oninput = $('volume').oninput = tune; tune();
let at = 0;
(function read() {
  spans.forEach((s, i) => s.classList.toggle('on', still || i < at));
  at = at > spans.length + 3 ? 0 : at + 1;
  if (!still) setTimeout(read, 190 / rate);
})();

/* ---------- install ---------- */
let withTool = 'uv ';
const code = () => `git clone https://github.com/Franklyc/Eidolon-Assist.git\ncd Eidolon-Assist\n${withTool}pip install -e .\npython eidolon_assist.py`;
$('code').textContent = code();
document.querySelectorAll('#term [role=radio]').forEach(b => b.onclick = () => {
  withTool = b.dataset.with; $('code').textContent = code();
  document.querySelectorAll('#term [role=radio]').forEach(o => o.setAttribute('aria-checked', o === b));
});
$('copy').onclick = async () => {
  try { await navigator.clipboard.writeText(code()); $('copy').textContent = 'Copied'; }
  catch { getSelection().selectAllChildren($('code')); }
  setTimeout(() => $('copy').textContent = 'Copy', 1500);
};

if (still) { const once = () => draw(0); once(); setInterval(once, 120); }
else (function frame(t) { draw(t); requestAnimationFrame(frame); })(0);
})();
