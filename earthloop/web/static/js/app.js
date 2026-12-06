// Main orchestration: poll -> apply state -> refresh panels and 3D view.
import { api } from './api.js';
import { initI18n, t, setLang, toggleLang, applyDom, lang, pick } from './i18n.js';
import { initSplitters, restoreLayout } from './splitter.js';
import { Viewport } from './viewport.js';
import {
  renderChannels, updateChannelValues, renderModelPane, renderInspector,
  appendLogs, applyLogFilters, fmt,
} from './panels.js';

const BOOT = window.__BOOTSTRAP__ || {};
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const S = {
  config: null,
  state: null,
  channels: [],
  assets: null,
  selection: null,          // {type:'channel'|'model'|'scene', ...}
  channelDetail: null,
  collapsed: new Set(['lidar', 'gnss']),
  filter: '',
  logFilters: { info: true, warn: true, error: true },
  lastLogTs: 0,
  lastScene: 0,
  job: null,
  busy: false,
  ticking: false,
  seenLogs: new Set(),
};

let vp;

// ─────────────────────────────────────────────────────────── init
async function boot() {
  initI18n(BOOT.i18n || {}, (BOOT.ui && BOOT.ui.lang) || 'en');
  applyDom();
  restoreLayout(BOOT.ui?.panels ? {
    left: BOOT.ui.panels.left_w, right: BOOT.ui.panels.right_w, bottom: BOOT.ui.panels.bottom_h,
  } : {});
  initSplitters(() => vp?.resize());

  renderModeTabs();
  bindTopbar();
  bindPanels();

  vp = new Viewport($('#viewport'), {
    pointSize: BOOT.ui?.viewport?.point_size ?? 0.055,
    onPick: (hit) => {
      S.selection = hit ? { type: 'scene', hit } : null;
      S.channelDetail = null;
      paintInspector();
      document.querySelectorAll('.ch.sel').forEach((e) => e.classList.remove('sel'));
    },
  });
  vp.resize();
  new ResizeObserver(() => vp.resize()).observe($('.viewport-wrap'));
  window.addEventListener('resize', () => vp.resize());

  S.config = await api.config().catch(() => null);
  await refreshMachines();
  await refreshScene();
  await refreshChannels();
  await refreshAssets();
  paintInspector();

  const poll = Math.max(120, BOOT.ui?.poll_ms ?? 200);
  setInterval(tick, poll);
  setInterval(() => { if (!S.busy) refreshAssets(); }, 4000);
  tick();
}

// ─────────────────────────────────────────────────────────── polling
async function tick() {
  if (S.ticking) return;              // prevent overlapping polls (they cause duplicate log lines)
  S.ticking = true;
  try {
    const st = await api.state();
    S.state = st;
    S.job = st.job;
    paintTop(st);
    paintHud(st);
    paintOverlay(st);
    vp.setPose(st.pose, st.operator);
    vp.setTruck(st.truck);

    if (st.playing && Date.now() - S.lastScene > (BOOT.ui?.scene_refresh_ms ?? 500)) {
      S.lastScene = Date.now();
      refreshScene(false);
    }
    await pumpLogs();
    await refreshChannels(true);
    if (S.selection?.type === 'channel') await refreshChannelDetail();
    else if (!S.selection) paintInspector();
  } catch (e) {
    /* if the server is restarting, the next poll recovers */
  } finally {
    S.ticking = false;
  }
}

async function pumpLogs() {
  const recs = await api.logs(S.lastLogTs).catch(() => []);
  if (!recs.length) return;
  S.lastLogTs = recs[recs.length - 1].ts;
  const fresh = recs.filter((r) => {
    const k = `${r.ts}|${r.stage}|${r.message}`;
    if (S.seenLogs.has(k)) return false;
    S.seenLogs.add(k);
    return true;
  });
  if (S.seenLogs.size > 2000) S.seenLogs = new Set([...S.seenLogs].slice(-1000));
  if (fresh.length) appendLogs($('#log'), fresh, S.logFilters, BOOT.ui?.log_buffer ?? 400);
}

async function refreshScene(full = true) {
  const sc = await api.scene().catch(() => null);
  if (!sc) return;
  S.state = sc;
  vp.setTerrain(sc.terrain);
  vp.setPlan(sc.plan_mesh);
  vp.setResidual(sc.residual_grid);
  vp.setTruck(sc.truck);
  if (vp.opts.showSlam) vp.setSlamMap(sc.slam_map);
}

async function refreshChannels(valuesOnly = false) {
  const ch = await api.channels().catch(() => null);
  if (!ch) return;
  S.channels = ch;
  const root = $('#channel-tree');
  if (valuesOnly && root.childElementCount) updateChannelValues(root, ch);
  else renderChannels(root, ch, { selected: S.selection?.id, filter: S.filter, collapsed: S.collapsed });
}

async function refreshAssets() {
  S.assets = await api.assets().catch(() => null);
  S.strategies = await api.strategies().catch(() => S.strategies);
  renderModelPane($('#model-pane'), S.assets, S.state, { selectedModel: S.selection?.name });
}

async function refreshMachines() {
  S.machines = await api.machines().catch(() => null);
  const sel = $('#machine');
  if (!S.machines) { sel.closest('label').classList.add('hidden'); return; }
  const cur = S.machines.current?.kind;
  sel.innerHTML = S.machines.items.map((m) =>
    `<option value="${esc(m.kind)}" ${m.kind === cur ? 'selected' : ''}>${esc(t('machine.' + m.kind, pick(m.label, m.kind)))}</option>`).join('');
  sel.disabled = S.machines.items.length < 2;
}

// Switch machine kind: the engine reloads its config and rebuilds the scene,
// so every panel is refreshed from scratch.
async function switchMachine(kind) {
  const st = await api.setMachine(kind).catch((err) => {
    appendLogs($('#log'), [{ ts: Date.now() / 1000, level: 'warn', stage: 'ui',
      message: err.body?.error || String(err) }], S.logFilters);
    return null;
  });
  if (!st) { await refreshMachines(); return; }
  S.state = st; S.selection = null; S.channelDetail = null;
  S.lastLogTs = 0; S.seenLogs = new Set(); $('#log').innerHTML = '';
  S.config = await api.config().catch(() => S.config);
  vp.setTerrain(st.terrain); vp.setPlan(st.plan_mesh); vp.setResidual(st.residual_grid);
  vp.setTruck(st.truck); vp.clearTrail();
  await refreshMachines();
  await refreshChannels();
  await refreshAssets();
  paintTop(st); paintHud(st); paintOverlay(st); paintInspector();
}

async function refreshChannelDetail() {
  if (S.selection?.type !== 'channel') return;
  S.channelDetail = await api.channel(S.selection.id).catch(() => null);
  paintInspector();
}

// ─────────────────────────────────────────────────────────── top bar
let modeNavBound = false;
function renderModeTabs() {
  const nav = $('#modes');
  nav.innerHTML = (BOOT.modes || []).map((m) =>
    `<button role="tab" data-mode="${m}" data-i18n="mode.${m}">${t('mode.' + m)}</button>`).join('');
  if (modeNavBound) return;
  modeNavBound = true;
  nav.addEventListener('click', async (e) => {
    const b = e.target.closest('[data-mode]');
    if (!b) return;
    const st = await api.mode(b.dataset.mode).catch(() => null);
    if (st) { S.state = st; paintTop(st); paintOverlay(st); }
  });
}

function bindTopbar() {
  $('#btn-play').addEventListener('click', async () => {
    const playing = S.state?.playing;
    S.state = await api.sim(playing ? 'pause' : 'play');
    paintTop(S.state);
  });
  $('#btn-reset').addEventListener('click', async () => {
    S.state = await api.sim('reset');
    S.lastScene = 0;
    await refreshScene();
    paintTop(S.state);
  });
  $('#speed').addEventListener('change', async (e) => {
    S.state = await api.sim('speed', parseFloat(e.target.value));
  });
  $('#machine').addEventListener('change', (e) => switchMachine(e.target.value));
  $('#btn-lang').addEventListener('click', () => {
    toggleLang();
    renderModeTabs();
    refreshMachines();
    paintTop(S.state); paintOverlay(S.state); paintInspector();
    renderChannels($('#channel-tree'), S.channels,
      { selected: S.selection?.id, filter: S.filter, collapsed: S.collapsed });
    renderModelPane($('#model-pane'), S.assets, S.state, { selectedModel: S.selection?.name });
  });
  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input,select,textarea')) return;
    if (e.code === 'Space') { e.preventDefault(); $('#btn-play').click(); }
    if (e.key === 'r' || e.key === 'R') vp.resetCamera();
  });
}

function paintTop(st) {
  if (!st) return;
  document.querySelectorAll('#modes [data-mode]').forEach((b) =>
    b.classList.toggle('active', b.dataset.mode === st.mode));

  const btn = $('#btn-play');
  btn.querySelector('span:last-child').textContent = st.playing ? t('common.stop') : t('common.start');
  btn.querySelector('span:first-child').className = st.playing ? 'ico-pause' : 'ico-play';
  btn.classList.toggle('primary', !st.playing);

  const link = $('#chip-link');
  const ok = st.safety?.link_ok;
  link.className = 'chip ' + (ok ? 'ok' : 'warn');
  link.textContent = ok ? t('link.online') : t('link.offline');

  const ctrl = $('#chip-ctrl');
  const auto = st.control?.mode === 'autonomous';
  ctrl.className = 'chip ' + (st.safety?.estop ? 'err' : auto ? 'auto' : '');
  ctrl.textContent = st.safety?.estop ? t('auto.estop')
    : auto ? t('auto.autonomous') : t('auto.manual');

  $('#chip-time').textContent = `t ${fmt(st.t, 1)} s`;
  $('#speed').value = String(st.speed);

  const jc = $('#job-chip');
  if (st.job && st.job.running) {
    jc.classList.remove('hidden');
    jc.className = 'chip warn';
    jc.textContent = `${st.job.stage} ${Math.round((st.job.progress || 0) * 100)}%`;
    S.busy = true;
  } else if (st.job && !st.job.running && S.busy) {
    S.busy = false;
    jc.className = 'chip ' + (st.job.error ? 'err' : 'ok');
    jc.textContent = `${st.job.stage} ${st.job.error ? 'failed' : 'done'}`;
    refreshAssets();
    refreshScene();
    setTimeout(() => jc.classList.add('hidden'), 4000);
  }
}

function paintHud(st) {
  if (!st) return;
  const m = st.machine || {}, pl = st.plan || {};
  const sf = st.surface?.truth || {}, sl = st.surface?.slam || {};
  const tk = st.truck;
  // Machine-specific rows come pre-formatted from the kit; the rest is common to every machine.
  const rows = (m.hud || []).map(([k, v]) => `<div><span class="k">${esc(k)}</span><b>${esc(v)}</b></div>`).join('');
  $('#hud').innerHTML = rows + `
    <div><span class="k">phase</span><b>${esc(st.operator?.phase || '–')} · c${st.operator?.cycle ?? 0}</b></div>
    <div><span class="k">plan</span><b>${fmt((pl.progress || 0) * 100, 1)} % · ${fmt(pl.remaining_m3, 1)} m³</b></div>
    <div><span class="k">task</span><b>${esc(pl.task || '–')} · ${fmt((pl.completion?.score || 0) * 100, 0)} %${pl.completion?.done ? ' ✓' : ''}</b></div>
    <div><span class="k">residual</span><b>${fmt(sf.rmse_m, 3)} m · ${fmt((sf.conformance || 0) * 100, 1)} %</b></div>
    <div><span class="k">map cov</span><b>${fmt((sl.coverage || 0) * 100, 0)} % · err ${fmt(Math.abs((sl.rmse_m || 0) - (sf.rmse_m || 0)) * 1000, 1)} mm</b></div>` +
    (tk ? `<div><span class="k">truck</span><b>${fmt(tk.load_m3, 2)} / ${fmt(tk.capacity_m3, 0)} m³ · ${fmt((tk.fill_ratio || 0) * 100, 0)} %${tk.trucks_filled ? ` · +${tk.trucks_filled} trucks` : ''}</b></div>` : '');
}

// ─────────────────────────────────────────────── per-mode overlays
function paintOverlay(st) {
  if (!st) return;
  const el = $('#mode-overlay');
  const h = { monitor: ovMonitor, plan: ovPlan, train: ovTrain,
              deploy: ovDeploy, autorun: ovAutorun }[st.mode];
  el.classList.toggle('wide', st.mode === 'train');
  el.innerHTML = h ? h(st) : '';
  bindOverlay(st);
}

function ovMonitor(st) {
  const v = st.volume || {};
  const sf = st.surface?.truth || {}, sl = st.surface?.slam || {}, sm = st.slam || {};
  const r0 = st.plan?.depth_below_surface_m || 1;
  return `<h5>${t('surf.title')}</h5>
    <div class="ctl-row"><span>${t('surf.rmse')}</span>
      <span><div class="meter ok"><i style="width:${Math.max(0, 100 - (sf.rmse_m || 0) / r0 * 100).toFixed(1)}%"></i></div></span>
      <span class="val">${fmt(sf.rmse_m, 3)}m</span></div>
    <div class="ctl-row"><span>${t('surf.conformance')}</span>
      <span><div class="meter ok"><i style="width:${((sf.conformance || 0) * 100).toFixed(1)}%"></i></div></span>
      <span class="val">${fmt((sf.conformance || 0) * 100, 1)}%</span></div>
    <div class="ctl-row"><span>${t('surf.remaining')}</span><span></span>
      <span class="val">${fmt(sf.remaining_m3, 2)}m³</span></div>
    <div class="ctl-row"><span>${t('surf.overcut')}</span><span></span>
      <span class="val">${sf.overcut_cells ?? 0}</span></div>
    <div class="ctl-row"><span>${t('surf.slam_err')}</span><span></span>
      <span class="val">${fmt(Math.abs((sl.rmse_m || 0) - (sf.rmse_m || 0)) * 1000, 1)}mm</span></div>
    <div class="ctl-row"><span>${t('surf.map_coverage')}</span>
      <span><div class="meter"><i style="width:${((sm.coverage || 0) * 100).toFixed(0)}%"></i></div></span>
      <span class="val">${fmt((sm.coverage || 0) * 100, 0)}%</span></div>
    <div class="ctl-row"><span>${t('surf.scan')}</span><span></span>
      <span class="val">${sm.last_points ?? 0}</span></div>
    <div class="ctl-row"><span>${t('surf.drift')}</span><span></span>
      <span class="val">${fmt((sm.pose_drift_m || 0) * 100, 1)}cm</span></div>
    <div class="ctl-row"><span>${t('link.volume')}</span><span></span>
      <span class="val">${fmt(v.compressed_gb_per_day, 0)}G</span></div>
    <div class="ctl-actions">
      <button class="btn tiny" data-safety="link:0">${t('link.offline')}</button>
      <button class="btn tiny" data-safety="link:1">${t('link.online')}</button>
    </div>`;
}

function ovPlan(st) {
  const p = st.plan || {};
  const mi = st.machine_info || {};
  const fields = S.config?.plan_fields || [];
  const row = (f) =>
    `<div class="ctl-row"><span>${esc(t(f.label, f.key))}</span>
      <span><input type="range" data-plan="${esc(f.key)}" min="${f.min}" max="${f.max}" step="${f.step}" value="${p[f.key]}"></span>
      <span class="val" data-planval="${esc(f.key)}">${fmt(p[f.key], 2)}${esc(f.unit || '')}</span></div>`;
  const ucs = mi.use_cases || [];
  const task = ucs.length > 1 ? `<div class="ctl-row"><span>${t('plan.task')}</span>
      <span><select data-plan-task>${ucs.map((u) =>
        `<option value="${esc(u.key)}" ${u.key === mi.task ? 'selected' : ''}>${esc(lang() === 'ko' ? (u.ko || u.key) : (u.en || u.key))}</option>`).join('')}</select></span>
      <span class="val"></span></div>` : '';
  return `<h5>${t('mode.plan')}</h5>
    ${task}
    ${fields.map(row).join('')}
    <div class="ctl-row"><span>${t('plan.volume')}</span><span></span>
      <span class="val">${fmt(p.planned_m3, 1)}m³</span></div>
    ${(p.completion?.criteria || []).map((c) => `<div class="ctl-row"><span>${esc(c.label)}</span>
      <span><div class="meter ${c.pass ? 'ok' : 'warn'}"><i style="width:${c.pass ? 100 : 30}%"></i></div></span>
      <span class="val">${fmt(c.value, 2)} ${esc(c.op)} ${c.limit}</span></div>`).join('')}
    ${p.lifts != null ? `<div class="ctl-row"><span>lifts</span><span></span>
      <span class="val">${p.lifts}</span></div>` : ''}
    <div class="ctl-actions"><button class="btn tiny primary" data-plan-apply>${t('plan.apply')}</button></div>`;
}

function lossSpark(hist) {
  if (!hist || hist.length < 2) return '';
  const W = 300, H = 74, P = 4;
  const series = [['loss', '#8fa3b8'], ['val_mae', '#c49a4e']];
  const paths = series.map(([k, c]) => {
    const v = hist.map((h) => h[k]).filter((x) => x != null);
    if (v.length < 2) return '';
    const lo = Math.min(...v), hi = Math.max(...v), rng = hi - lo || 1;
    const d = v.map((y, i) => `${i ? 'L' : 'M'}${(P + i / (v.length - 1) * (W - 2 * P)).toFixed(1)},${(P + (1 - (y - lo) / rng) * (H - 2 * P)).toFixed(1)}`).join('');
    return `<path d="${d}" fill="none" stroke="${c}" stroke-width="1.6"/>`;
  }).join('');
  const last = hist[hist.length - 1];
  return `<div class="strat-sub">${t('train.curve')} · epoch ${last.epoch}</div>
    <svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${paths}</svg>
    <div class="spark-leg"><span><i style="background:#8fa3b8"></i>${t('train.loss')} ${fmt(last.loss, 4)}</span>
      <span><i style="background:#c49a4e"></i>${t('train.val_mae')} ${fmt(last.val_mae, 4)}</span>
      <span>R² ${fmt(last.val_r2, 3)}</span></div>`;
}

function ovTrain(st) {
  const j = st.job;
  const SG = S.strategies || { items: [] };
  const cur = SG.current;
  const item = SG.items.find((x) => x.key === cur);
  const pct = (v) => (v == null ? '–' : Math.round(v) + '%');
  const list = SG.items.map((x, i) => `
    <div class="strat ${x.key === cur ? 'on' : ''}" data-strategy="${x.key}">
      <span class="rk">${i + 1}</span><span class="nm">${esc(lang() === 'en' ? x.label_en : x.label)}</span>
      <span class="bar"><i style="width:${Math.min(100, (x.score.avg || 0) / 1.2)}%"></i></span>
      <span class="pc">${pct(x.score.avg)}</span></div>`).join('');
  const sets = item ? Object.entries(item.set || {}) : [];
  return `<h5>${t('mode.train')} · ${t('train.strategy')}</h5>
    <div class="strat-sub">${t('train.strategy_rank')}</div>
    <div class="strat-list">${list}</div>
    ${item ? `<div class="strat-card">
      <div class="nm">${esc(lang() === 'en' ? item.label_en : item.label)}</div>
      <div class="desc">${esc(lang() === 'en' ? item.desc_en : item.desc)}</div>
      <div class="kv"><span>${t('train.dataset_name')}</span><b>${esc(item.dataset || '-')}</b></div>
      ${sets.map(([k, v]) => `<div class="kv"><span>${esc(k)}</span><b>${esc(String(v))}</b></div>`).join('')}
      <div class="kv"><span>${t('train.vs_teacher')}</span><b>${pct(item.score.std)} / ${pct(item.score.div)} / ${pct(item.score.hard)}</b></div>
    </div>` : ''}
    ${j && (j.stage === 'train' || j.stage === 'strategy_dataset') ? `<div class="ctl-row"><span>${j.stage === 'train' ? t('train.progress') : t('train.dataset')}${j.strategy ? '' : ''}</span>
      <span><div class="meter"><i style="width:${((j.progress || 0) * 100).toFixed(0)}%"></i></div></span>
      <span class="val">${j.running ? Math.round((j.progress || 0) * 100) + '%' : (j.error ? 'err' : 'ok')}</span></div>
      ${lossSpark(j.history)}` : ''}
    <div class="ctl-actions">
      <button class="btn tiny" data-job="strategy_dataset">${t('train.dataset')}</button>
      <button class="btn tiny primary" data-job="train">${t('train.start')}</button>
    </div>`;
}

function ovDeploy(st) {
  const a = st.deploy?.active;
  const v = (S.assets?.validations || []).find((x) => x && a && x.model === a.model);
  return `<h5>${t('mode.deploy')}</h5>
    <div class="ctl-row"><span>${t('deploy.active')}</span><span></span>
      <span class="val">${a ? a.model.slice(-9) : '–'}</span></div>
    ${v ? v.gates.map((g) => `<div class="ctl-row"><span>${pick(g.label_i18n, g.label)}</span>
        <span><div class="meter ${g.pass ? 'ok' : 'warn'}"><i style="width:${g.pass ? 100 : 25}%"></i></div></span>
        <span class="val">${fmt(g.value, 3)}</span></div>`).join('') : ''}
    <div class="ctl-row"><span>history</span><span></span>
      <span class="val">${(st.deploy?.history || []).length}</span></div>
    <div class="ctl-actions">
      <button class="btn tiny" data-job="validate">validate</button>
      <button class="btn tiny primary" data-job="deploy">${t('deploy.send')}</button>
      <button class="btn tiny" data-job="rollback">${t('deploy.rollback')}</button>
    </div>`;
}

function ovAutorun(st) {
  const c = st.control || {}, s = st.safety || {};
  const auto = c.mode === 'autonomous';
  return `<h5>${t('mode.autorun')}</h5>
    <div class="ctl-row"><span>${t('auto.mode')}</span>
      <span><div class="meter ${auto ? '' : 'ok'}"><i style="width:${((c.blend || 0) * 100).toFixed(0)}%"></i></div></span>
      <span class="val">${auto ? 'AUTO' : 'MAN'}</span></div>
    <div class="ctl-row"><span>${t('auto.latency')}</span><span></span>
      <span class="val">${c.inference_ms_p99 != null ? fmt(c.inference_ms_p99, 2) + 'ms' : '–'}</span></div>
    <div class="ctl-row"><span>${t('deploy.active')}</span><span></span>
      <span class="val">${st.deploy?.active ? st.deploy.active.model.slice(-9) : '–'}</span></div>
    <div class="ctl-row"><span>${t('surf.rmse')}</span><span></span>
      <span class="val">${fmt(st.surface?.truth?.rmse_m, 3)}m</span></div>
    <div class="ctl-row"><span>${t('surf.conformance')}</span>
      <span><div class="meter ok"><i style="width:${((st.surface?.truth?.conformance || 0) * 100).toFixed(1)}%"></i></div></span>
      <span class="val">${fmt((st.surface?.truth?.conformance || 0) * 100, 1)}%</span></div>
    <div class="ctl-row"><span>${t('surf.dres_pred')}</span><span></span>
      <span class="val">${fmt((st.surface?.dres_pred_m || 0) * 1000, 2)}mm</span></div>
    <div class="ctl-row"><span>${t('auto.deadman')} / geofence</span><span></span>
      <span class="val">${s.deadman ? '●' : '○'} ${s.geofence_ok ? '●' : '○'}</span></div>
    <div class="ctl-actions">
      <button class="btn tiny ${auto ? '' : 'primary'}" data-ctrl="${auto ? 'manual' : 'autonomous'}">
        ${auto ? t('auto.manual') : t('auto.autonomous')}</button>
      <button class="btn tiny" data-safety="deadman:${s.deadman ? 0 : 1}">${t('auto.deadman')}</button>
      <button class="btn tiny danger" data-safety="estop:${s.estop ? 0 : 1}">${t('auto.estop')}</button>
    </div>`;
}

function bindOverlay(st) {
  const el = $('#mode-overlay');
  el.querySelectorAll('input[data-plan]').forEach((inp) => {
    inp.addEventListener('input', () => {
      const lbl = el.querySelector(`[data-planval="${inp.dataset.plan}"]`);
      if (lbl) lbl.textContent = fmt(parseFloat(inp.value), 2) + lbl.textContent.replace(/[\d.\-]/g, '').trim();
    });
  });
  el.querySelector('[data-plan-apply]')?.addEventListener('click', async () => {
    const patch = {};
    el.querySelectorAll('input[data-plan]').forEach((i) => { patch[i.dataset.plan] = parseFloat(i.value); });
    const ts = el.querySelector('[data-plan-task]');
    if (ts) patch.task = ts.value;
    const res = await api.plan(patch).catch(() => null);
    if (res) {
      S.state = res; vp.setPlan(res.plan_mesh); vp.setTerrain(res.terrain);
      vp.setResidual(res.residual_grid); vp.setTruck(res.truck); paintOverlay(res);
    }
  });
  el.querySelectorAll('[data-safety]').forEach((b) => {
    b.addEventListener('click', async () => {
      const [k, v] = b.dataset.safety.split(':');
      await api.safety({ [k]: v === '1' }).catch(() => null);
    });
  });
  el.querySelector('[data-ctrl]')?.addEventListener('click', async (e) => {
    const mode = e.currentTarget.dataset.ctrl;
    try { S.state = await api.control(mode); }
    catch (err) {
      appendLogs($('#log'), [{ ts: Date.now() / 1000, level: 'warn', stage: 'autorun',
        message: 'No active model is deployed. Run train, validate and deploy first.' }], S.logFilters);
    }
  });
  el.querySelectorAll('[data-job]').forEach((b) => b.addEventListener('click', () => startJob(b.dataset.job)));
  el.querySelectorAll('[data-strategy]').forEach((b) => b.addEventListener('click', async () => {
    S.strategies = await api.setStrategy(b.dataset.strategy).catch(() => S.strategies);
    paintOverlay(S.state);
  }));
}

// ─────────────────────────────────────────────────────────── panel bindings
function bindPanels() {
  $('#channel-tree').addEventListener('click', async (e) => {
    const g = e.target.closest('.grp-head');
    if (g) {
      const key = g.parentElement.dataset.group;
      S.collapsed.has(key) ? S.collapsed.delete(key) : S.collapsed.add(key);
      g.parentElement.classList.toggle('collapsed');
      return;
    }
    const c = e.target.closest('.ch');
    if (!c) return;
    document.querySelectorAll('.ch.sel').forEach((x) => x.classList.remove('sel'));
    c.classList.add('sel');
    S.selection = { type: 'channel', id: c.dataset.ch };
    await refreshChannelDetail();
  });

  $('#ch-filter').addEventListener('input', (e) => {
    S.filter = e.target.value;
    renderChannels($('#channel-tree'), S.channels,
      { selected: S.selection?.id, filter: S.filter, collapsed: S.collapsed });
  });

  $('#model-pane').addEventListener('click', (e) => {
    const j = e.target.closest('[data-job]');
    if (j) return startJob(j.dataset.job);
    const m = e.target.closest('[data-model]');
    if (m) {
      S.selection = { type: 'model', name: m.dataset.model };
      S.channelDetail = null;
      renderModelPane($('#model-pane'), S.assets, S.state, { selectedModel: m.dataset.model });
      paintInspector();
    }
  });
  $('#btn-refresh-assets').addEventListener('click', refreshAssets);

  for (const lv of ['info', 'warn', 'error']) {
    $(`#flt-${lv}`).addEventListener('change', (e) => {
      S.logFilters[lv] = e.target.checked;
      applyLogFilters($('#log'), S.logFilters);
    });
  }
  $('#btn-clear-log').addEventListener('click', () => { $('#log').innerHTML = ''; });

  const map = { 'tgl-points': 'showPoints', 'tgl-plan': 'showPlan',
                'tgl-machine': 'showMachine', 'tgl-grid': 'showGrid',
                'tgl-residual': 'showResidual', 'tgl-slam': 'showSlam',
                'tgl-truck': 'showTruck', 'tgl-follow': 'follow' };
  for (const [id, key] of Object.entries(map)) {
    $('#' + id).addEventListener('change', (e) => {
      vp.setOption(key, e.target.checked);
      if (key === 'showSlam' && e.target.checked) refreshScene(false);
    });
  }
  $('#btn-camera').addEventListener('click', () => vp.resetCamera());
}

async function startJob(stage) {
  const params = {};
  if (stage === 'acquire' || stage === 'pipeline') { params.episodes = 2; params.seconds = 60; }
  if (stage === 'strategy_dataset' && S.strategies?.current) params.strategy = S.strategies.current;
  if (stage === 'train' || stage === 'pipeline') {
    params.epochs = 12;
    if (S.strategies?.current) params.strategy = S.strategies.current;
  }
  if (stage === 'autorun') params.seconds = 30;
  try {
    await api.runJob(stage, params);
    S.busy = true;
  } catch (err) {
    appendLogs($('#log'), [{ ts: Date.now() / 1000, level: 'warn', stage,
      message: err.body?.error || String(err) }], S.logFilters);
  }
}

function paintInspector() {
  renderInspector($('#inspector'), {
    selection: S.selection, channel: S.channelDetail,
    state: S.state, config: S.config, assets: S.assets,
  });
}

boot();
