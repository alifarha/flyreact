// Automated check of the viewer: opens a recorded clip and live mode in headless Chrome and tests the basics.
// Run it after ANY change to viewer/:   node pipeline/check_viewer.mjs
// Needs Google Chrome and Node 22+. Starts its own web server; nothing has to be running.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const ROOT = new URL('../', import.meta.url).pathname;
const WEB = 8791, DBG = 9391, BASE = `http://localhost:${WEB}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
const check = (name, ok, detail = '') => { results.push(ok); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  (' + detail + ')' : ''}`); };

const server = spawn('python3', ['-m', 'http.server', String(WEB), '--directory', join(ROOT, 'viewer')], { stdio: 'ignore' });
// Reference for the video-file check: the looming test clip in the offline pipeline (3 Brian2 runs) gives
// 5 escape bursts, a mean giant-fiber rate of 40.5 Hz and a Fly Score of 61. viewer/data/check_loom.mp4 is that clip.
const profile = mkdtempSync(join(tmpdir(), 'flyreact-check-'));
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`, '--window-size=1440,900',
  '--autoplay-policy=no-user-gesture-required', 'about:blank'], { stdio: 'ignore' });
const cleanup = () => { chrome.kill(); server.kill(); try { rmSync(profile, { recursive: true, force: true }); } catch { /* ignore */ } };

try {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    await sleep(200);
    try { target = (await (await fetch(`http://localhost:${DBG}/json`)).json()).find((t) => t.type === 'page'); } catch { /* not up yet */ }
  }
  if (!target) throw new Error('Chrome did not start');
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let id = 0; const pending = new Map(), errors = [];
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
    if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
    if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.push(m.params.args.map((a) => a.value || a.description).join(' '));
  };
  const send = (method, params = {}) => new Promise((res) => { pending.set(++id, res); ws.send(JSON.stringify({ id, method, params })); });
  const run = async (expression) => {
    const r = await send('Runtime.evaluate', { expression: `(async () => { ${expression} })()`, awaitPromise: true, returnByValue: true });
    if (r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || 'evaluate failed');
    return r.result.result.value;
  };
  await send('Runtime.enable'); await send('Page.enable');
  const open = async (hash) => {
    await send('Page.navigate', { url: 'about:blank' });
    await send('Page.navigate', { url: `${BASE}/#${hash}` });
    for (let i = 0; i < 150; i++) { await sleep(200); if (await run(`return !!(window.S && S.clip && document.getElementById('loading').classList.contains('done'))`).catch(() => false)) return true; }
    return false;
  };

  // ---- 1. a recorded clip ----
  check('recorded clip loads', await open('test_loom_dark'));
  const clip = await run(`
    const t0 = S.t, text0 = document.getElementById('time').textContent; let escape = false, slow = false;
    const end = performance.now() + 5000;
    let label = null, fired = '';
    while (performance.now() < end) {
      const e = document.getElementById('escape'), on = e.classList.contains('on'); escape ||= on; slow ||= S.eff < 1;
      if (on && !label) {                                                               // wide layout: the message is a chip in the dock, nothing sits on the brain
        const r = e.getBoundingClientRect(), st = document.getElementById('stage'), dock = document.getElementById('transport'), cv = document.getElementById('gl');
        const kids = [...st.children].filter((k) => k !== cv && k.getClientRects().length && getComputedStyle(k).opacity > 0.05 && !k.classList.contains('ring') && k.id !== 'vignette').map((k) => k.id || k.className);
        label = { title: document.getElementById('escapeTitle').textContent, wide: matchMedia('(min-width: 1240px) and (min-aspect-ratio: 5/4)').matches, inDock: dock.contains(e), onBrain: kids,
          inView: r.left >= 0 && r.right <= innerWidth && r.top >= 0 && r.bottom <= innerHeight, line: !!document.getElementById('escLine') };
      }
      if (!on && e.classList.contains('show')) fired = document.getElementById('escapeTitle').textContent + ' / ' + document.getElementById('escapeSub').textContent;
      await new Promise(r => setTimeout(r, 40));
    }
    return { moved: S.t !== t0, timeText: document.getElementById('time').textContent, text0, escape, slow, label, fired,
      optic: document.getElementById('v_opticL').textContent, score: document.getElementById('scoreNum').textContent,
      shapes: !!S.shapes, variants: (S.base.variants || []).length, eye: !!S.eye.test_loom_dark };`);
  check('clip: playback advances', clip.moved);
  check('clip: time readout updates', clip.timeText !== clip.text0 && clip.timeText !== '0.0 s', clip.timeText);
  check('clip: escape panel fires on the looming clip', clip.escape);
  check('clip: slow motion at the escape', clip.slow);
  check('clip: the escape message says what is happening in plain words, in the dock on a wide screen, with nothing drawn over the brain', clip.label && clip.label.title === 'Escape reflex firing' && clip.label.inView && !clip.label.line && (!clip.label.wide || (clip.label.inDock && clip.label.onBrain.length === 0)), JSON.stringify(clip.label));
  check('clip: after the burst the label says how many times it fired', /^Escape reflex fired \/ \d+ times? so far$/.test(clip.fired), clip.fired);
  check('clip: region readout filled', /Hz|silent/.test(clip.optic), clip.optic);
  check('clip: score shown', clip.score === '61', clip.score);
  check('clip: neuron shapes, cut-pathway runs and eye image loaded', clip.shapes && clip.variants === 3 && clip.eye);
  const card = await run(`const c = S.makeCard(), x = c.getContext('2d'), px = (X, Y) => [...x.getImageData(X, Y, 1, 1).data].slice(0, 3);
    const sum = (a) => a[0] + a[1] + a[2]; let lit = 0;                                 // bright pixels inside the stage = the brain was copied in
    const st = x.getImageData(560, 120, 500, 330).data; for (let i = 0; i < st.length; i += 4) if (st[i] + st[i + 1] + st[i + 2] > 240) lit++;
    return { w: c.width, h: c.height, paper: sum(px(6, 320)), stage: sum(px(470, 300)), scoreCard: sum(px(300, 400)), lit };`);
  check('clip: result card renders in the page design (paper, white score card, brain in the dark stage)',
    card.w === 1200 && card.h === 630 && card.paper > 650 && card.stage < 90 && card.scoreCard > 750 && card.lit > 2000, JSON.stringify(card));
  const qol = await run(`
    const key = (k) => document.body.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }));
    const wait = (ms) => new Promise(r => setTimeout(r, ms));
    document.getElementById('btnPlay').click(); await wait(100);                     // pause
    const wasPlaying = S.playing; S.t = 2; S.prevT = 2; key('ArrowRight'); const stepped = S.t; key('ArrowLeft'); const back = S.t;
    const id0 = S.clip.clip; key('ArrowDown'); await wait(1500); const id1 = S.clip.clip; key('ArrowUp'); await wait(1500);
    const sp = document.getElementById('speed'); sp.value = '0.5'; sp.dispatchEvent(new Event('change'));
    return { wasPlaying, stepped, back, id0, id1, id2: S.clip.clip, saved: localStorage.getItem('flyreact.prefs') };`);
  check('clip: arrow keys step through time', !qol.wasPlaying && Math.abs(qol.stepped - 2.5) < 0.01 && Math.abs(qol.back - 2) < 0.01, `${qol.stepped} then ${qol.back}`);
  check('clip: arrow keys switch clips and come back', qol.id1 !== qol.id0 && qol.id2 === qol.id0, `${qol.id0} -> ${qol.id1} -> ${qol.id2}`);
  const kept = await open('test_loom_dark') && await run(`return { speed: document.getElementById('speed').value, s: S.speed };`);
  check('clip: the chosen speed is remembered after a reload', kept && kept.speed === '0.5' && kept.s === 0.5, JSON.stringify(kept));
  await run(`localStorage.removeItem('flyreact.prefs');`);
  const pick = await run(`
    const wait = (ms) => new Promise(r => setTimeout(r, ms));
    const el = (id) => document.getElementById(id), btn = el('btnCrate'), crate = el('crate'), list = el('clips');
    const shown = (e) => e.getClientRects().length > 0;
    const before = { btn: shown(btn), list: shown(list), label: el('npTitle').textContent, score: el('npScore').textContent };
    btn.click(); await wait(500);
    const clips = [...list.querySelectorAll('.clip')], vw = innerWidth, vh = innerHeight, lr = crate.getBoundingClientRect();
    const tabs = [...el('crateTabs').children].map((t) => t.firstChild.textContent + ' ' + t.lastChild.textContent);
    const open = { list: shown(list), sideways: list.scrollWidth > list.clientWidth + 1, inView: lr.left >= 0 && lr.right <= vw && lr.top >= 0 && lr.bottom <= vh, count: clips.length,
      tabs, tabSum: [...el('crateTabs').children].reduce((n, t) => n + Number(t.lastChild.textContent), 0) };
    document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true })); await wait(300);
    const keysHeld = S.clip.clip === 'test_loom_dark';                                // arrows must not switch clips behind the open crate
    list.querySelector('.clip[data-id="html_racer"]').click(); await wait(1500);
    return { before, open, keysHeld, clip: S.clip.clip, closed: !shown(list), label: el('npTitle').textContent, playing: document.body.classList.contains('playing') };`);
  check('crate: the record in the dock names the clip and its score', pick.before.btn && !pick.before.list && pick.before.label === 'Looming dark disc' && pick.before.score === '61', `${pick.before.label}, ${pick.before.score}`);
  check('crate: opens every clip in view, with group tabs that count them', pick.open.list && !pick.open.sideways && pick.open.inView && pick.open.count > 10 && pick.open.tabs.length >= 4 && pick.open.tabSum === pick.open.count && pick.keysHeld, JSON.stringify(pick.open));
  check('crate: picking a clip loads it and closes the crate', pick.clip === 'html_racer' && pick.closed && pick.label === 'Racing' && pick.playing, `${pick.clip}, ${pick.label}`);
  const pv = await run(`
    const wait = (ms) => new Promise(r => setTimeout(r, ms));
    const el = (id) => document.getElementById(id), list = el('clips'), pk = el('peek');
    el('btnCrate').click(); await wait(2500);                                         // open the list; eye thumbnails load
    const ink = (cv) => { const d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data; let s = 0; for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2]; return s; };
    const chips = [...list.querySelectorAll('.clip[data-id]:not(.liveEntry)')];
    const kinds = chips.map((b) => { const t = b.querySelector('.th'); return t && ink(t) > 0 ? t.dataset.kind : 'none'; });
    const over = (id) => list.querySelector('.clip[data-id="' + id + '"]').dispatchEvent(new PointerEvent('pointerover', { bubbles: true, pointerType: 'mouse' }));
    over('test_loom_dark'); await wait(900);
    const r = pk.getBoundingClientRect();
    const a = { shown: !pk.hidden, title: el('peekTitle').textContent, note: el('peekNote').textContent, media: ink(el('peekMedia')),
      inView: r.left >= 0 && r.top >= 0 && r.bottom <= innerHeight, right: Math.round(r.right), eye: getComputedStyle(el('eye')).visibility };
    over('wardogs_fps'); await wait(3000);
    const g = { title: el('peekTitle').textContent, note: el('peekNote').textContent, media: ink(el('peekMedia')), blank: (6 + 6 + 11) * 320 * 240 };
    list.dispatchEvent(new PointerEvent('pointerleave')); await wait(100);
    const hidden = pk.hidden; el('btnCrate').click();
    return { kinds, a, g, hidden };`);
  const nEye = pv.kinds.filter((k) => k === 'eye').length, nPrint = pv.kinds.filter((k) => k === 'print').length;
  check('clips: every chip has a picture (eye view where stored, otherwise a fingerprint)', nEye + nPrint === pv.kinds.length && nEye >= 10 && nPrint >= 3, `${nEye} eye views, ${nPrint} fingerprints`);
  check('preview: pointing at a clip shows it in the left column', pv.a.shown && pv.a.title === 'Looming dark disc' && pv.a.media > 0 && pv.a.inView && pv.a.right <= 420 && pv.a.eye === 'hidden', JSON.stringify(pv.a));
  check('preview: a game shows simulated activity and says no picture is stored', pv.g.title === 'Wardogs' && /No picture of the game is stored/.test(pv.g.note) && pv.g.media > pv.g.blank * 1.15, `${pv.g.media} vs blank ${pv.g.blank}`);
  check('preview: goes away when the pointer leaves', pv.hidden);

  const own = await run(`
    const wait = (ms) => new Promise(r => setTimeout(r, ms));
    const el = (id) => document.getElementById(id), btn = el('btnOwn'), menu = el('ownMenu');
    const shown = (e) => e.getClientRects().length > 0;
    let fileAsked = 0; el('fileInput').click = () => { fileAsked++; };                  // no real file dialog in the check
    const before = { btn: shown(btn), menu: shown(menu), label: btn.textContent.trim() };
    btn.click(); await wait(300);
    const r = menu.getBoundingClientRect(), items = [...menu.querySelectorAll('[data-src]')].filter(shown).map((b) => b.dataset.src);
    const open = { items, inView: r.left >= 0 && r.right <= innerWidth && r.top >= 0 && r.bottom <= innerHeight, aboveDock: r.bottom <= btn.getBoundingClientRect().top };
    menu.querySelector('[data-src="file"]').click(); await wait(200);
    const file = { asked: fileAsked, closed: !shown(menu), stillClip: !S.live };
    btn.click(); await wait(200); menu.querySelector('[data-src="pad"]').click(); await wait(600);
    const live = { on: !!S.live, source: S.live && S.live.source, closed: !shown(menu), btn: shown(btn) };
    btn.click(); await wait(200);
    const marked = [...menu.querySelectorAll('[aria-checked="true"]')].map((b) => b.dataset.src); btn.click();
    return { before, open, file, live, marked };`);
  check('own input: a button in the dock opens a menu of inputs, in view above the dock', own.before.btn && !own.before.menu && own.before.label === 'Show it your own' && own.open.items.includes('file') && own.open.items.includes('pad') && own.open.items.length >= 2 && own.open.inView && own.open.aboveDock, JSON.stringify(own.open));
  check('own input: "Open a video" asks for a file and stays on the clip until one is chosen', own.file.asked === 1 && own.file.closed && own.file.stillClip, JSON.stringify(own.file));
  check('own input: picking the pad starts live mode, and the menu marks the current input', own.live.on && own.live.source === 'pad' && own.live.closed && own.live.btn && own.marked.join() === 'pad', JSON.stringify({ ...own.live, marked: own.marked }));

  // ---- 2. live mode ----
  check('live mode opens', await open('live') && await run(`return !!S.live`));
  const ready = await run(`const end = performance.now() + 60000; while (performance.now() < end && !(S.live.ready && S.live.simT > 0.5)) await new Promise(r => setTimeout(r, 200)); return S.live.ready && S.live.simT > 0.5;`);
  check('live: wiring loads and the simulation runs', ready);
  if (ready) {
    const live = await run(`
      const L = S.live, wait = (ms) => new Promise(r => setTimeout(r, ms)), btn = (id) => document.getElementById(id);
      const quiet = L.rates[5];
      let thrown = 0, hit = 0, sideOk = 0, sideWrong = 0;
      for (let k = 0; k < 4; k++) {
        while (btn('padThrow').disabled) await wait(50);
        const e0 = L.escapes; btn('padThrow').click(); const side = L.pad.anim.x < 160 ? 'left' : 'right'; let seen = '';
        const end = performance.now() + 2200;
        while (performance.now() < end) { const m = btn('escapeSub').textContent.match(/threat on the (\\w+)/); if (m) seen = m[1]; await wait(40); }
        thrown++; if (L.escapes > e0) hit++; if (seen === side) sideOk++; else if (seen) sideWrong++;
      }
      while (btn('padSweep').disabled) await wait(50);
      const e1 = L.escapes; btn('padSweep').click(); await wait(2200); const sweepEscapes = L.escapes - e1;
      btn('senseSugar').click(); await wait(2500); const sugar = L.mn9;
      btn('senseBitter').click(); await wait(2500); const both = L.mn9;
      btn('senseSugar').click(); btn('senseBitter').click();
      return { quiet, thrown, hit, sideOk, sideWrong, sweepEscapes, sugar, both, cost: L.cost, score: L.getScore().score, info: btn('liveInfo').textContent };`);
    check('live: silent on a blank screen', live.quiet === 0);
    check('live: every thrown disc fires the escape circuit', live.hit === live.thrown, `${live.hit} of ${live.thrown}`);
    check('live: threat side mostly right, at most one wrong', live.sideOk >= 2 && live.sideWrong <= 1, `${live.sideOk} right, ${live.sideWrong} wrong, ${live.thrown - live.sideOk - live.sideWrong} undecided of ${live.thrown}`);
    check('live: a sideways bar does not', live.sweepEscapes === 0);
    check('live: sugar drives the feeding motor neuron', live.sugar > 30, `${live.sugar.toFixed(0)} Hz`);
    check('live: bitter suppresses it', live.both < live.sugar / 3, `${live.both.toFixed(0)} Hz`);
    const file = await run(`
      const L = S.live, wait = (ms) => new Promise(r => setTimeout(r, ms));
      const blob = await (await fetch('data/check_loom.mp4')).blob();
      const dt = new DataTransfer(); dt.items.add(new File([blob], 'check_loom.mp4', { type: 'video/mp4' }));
      const inp = document.getElementById('fileInput'); inp.files = dt.files; inp.dispatchEvent(new Event('change'));
      await wait(700);
      if (L.source !== 'file') return { played: false };
      const g0 = L.gfCount || 0, s0 = L.simT;                    // count spikes over simulated time, exactly
      await wait(10000);
      const out = { played: true, escapes: L.escapes, gfMean: (L.gfCount - g0) / (L.simT - s0) / 2, simSeconds: L.simT - s0, score: L.getScore().score, awake: L.awake };
      document.getElementById('srcPad').click(); await wait(300);
      return out;`);
    check('live: plays a video file', file.played);
    if (file.played) {
      check('live video: escape bursts match the offline pipeline (5)', file.escapes >= 4 && file.escapes <= 6, `${file.escapes}`);
      check('live video: giant-fiber rate matches the offline pipeline (40.5 Hz)', Math.abs(file.gfMean - 40.5) < 6, `${file.gfMean.toFixed(1)} Hz over ${file.simSeconds.toFixed(1)} simulated s`);
      check('live video: the simulation keeps up with real time under load', file.simSeconds > 9.5, `${file.simSeconds.toFixed(1)} simulated s in 10 s`);
      check('live video: Fly Score matches the offline pipeline (61)', Math.abs(file.score - 61) <= 4, `${file.score}`);
    }
    const rec = await run(`
      const wait = (ms) => new Promise(r => setTimeout(r, ms)), btn = (id) => document.getElementById(id);
      while (btn('padThrow').disabled) await wait(50);
      const p = S.recordLive('Check recording', 3, false); await wait(300); btn('padThrow').click();
      const doc = await p;
      await new Promise(r => { location.hash = '#' + doc.clip; setTimeout(r, 1500); });
      const t0 = S.t; await wait(600);
      return { bins: doc.nBins, escapes: doc.escapeEvents.length, active: doc.nActive, plays: S.clip.clip === doc.clip && S.t !== t0, inLive: !!S.live,
        chip: !!document.querySelector('.clip[data-id="' + doc.clip + '"]') };`);
    check('live: a 3-second recording becomes a playable clip', rec.bins === 30 && rec.active > 1000 && rec.plays && rec.chip && !rec.inLive, `${rec.bins} bins, ${rec.active} active neurons, ${rec.escapes} escape`);
    check('live: the recording caught the thrown disc', rec.escapes >= 1);
    check('live: keeps up with real time', live.cost < 1, `${Math.round(live.cost * 100)} % of one core`);
    check('live: status line shows', live.info.includes('escape'), live.info);
  }
  check('no JavaScript errors', errors.length === 0, errors.slice(0, 3).join(' | '));
} catch (err) {
  check('check ran to the end', false, String(err.message || err));
} finally {
  cleanup();
}
const failed = results.filter((r) => !r).length;
console.log(`\n${results.length - failed} of ${results.length} checks passed`);
process.exit(failed ? 1 : 0);
