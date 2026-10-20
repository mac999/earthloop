// Left/right/bottom panel rendering. Kept close to pure functions; called from app.js.
import { t, pick, lang } from './i18n.js';

export const GROUP_KEY = {
  imu: 'ch.group.imu', rotary: 'ch.group.rotary', lidar: 'ch.group.lidar',
  gnss: 'ch.group.gnss', hydraulic: 'ch.group.hydraulic',
  can: 'ch.group.can', derived: 'ch.group.derived', slam: 'ch.group.slam',
  truck: 'ch.group.truck',
};
const GROUP_COLOR = {
  imu: 'var(--s1)', rotary: 'var(--s5)', lidar: 'var(--s3)',
  gnss: 'var(--s4)', hydraulic: 'var(--s6)', can: 'var(--s2)',
  derived: 'var(--accent)', slam: 'var(--ok)', truck: 'var(--s6)',
};
const ORDER = ['slam', 'truck', 'can', 'derived', 'imu', 'rotary', 'hydraulic', 'gnss', 'lidar'];

const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

export function fmt(v, digits = 2) {
  if (v === null || v === undefined) return '–';
  if (Array.isArray(v)) return v.map((x) => fmt(x, digits)).join(', ');
  if (typeof v === 'number') {
    if (!isFinite(v)) return '–';
    const a = Math.abs(v);
    if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2);
    return v.toFixed(a >= 1000 ? 0 : digits);
  }
  if (typeof v === 'boolean') return v ? t('common.on') : t('common.off');
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
}

// ───────────────────────────────────────────── left: channel tree
export function renderChannels(root, channels, { selected, filter, collapsed }) {
  const q = (filter || '').trim().toLowerCase();
  const byGroup = new Map();
  for (const c of channels) {
    const label = pick(c.label, c.id);
    if (q && !(c.id.toLowerCase().includes(q) || label.toLowerCase().includes(q))) continue;
    if (!byGroup.has(c.group)) byGroup.set(c.group, []);
    byGroup.get(c.group).push(c);
  }
  const groups = ORDER.filter((g) => byGroup.has(g))
    .concat([...byGroup.keys()].filter((g) => !ORDER.includes(g)));

  root.innerHTML = groups.map((g) => {
    const items = byGroup.get(g);
    const isCol = collapsed.has(g) ? ' collapsed' : '';
    return `<section class="grp${isCol}" data-group="${esc(g)}">
      <div class="grp-head">
        <span class="caret">▾</span>
        <span class="dot" style="background:${GROUP_COLOR[g] || 'var(--fg-faint)'}"></span>
        <span>${esc(t(GROUP_KEY[g] || g, g))}</span>
        <span class="count">${items.length}</span>
      </div>
      <div class="grp-items">${items.map((c) => {
        const v = c.value;
        const isLabel = c.meta?.is_label ? ' label-ch' : '';
        const sel = c.id === selected ? ' sel' : '';
        const dim = (typeof v === 'number' && Math.abs(v) < 1e-9) ? ' dim' : '';
        return `<div class="ch${sel}${isLabel}" data-ch="${esc(c.id)}" title="${esc(c.id)}">
            <span class="nm">${esc(pick(c.label, c.id))}</span>
            <span class="vl${dim}">${esc(fmt(v))}</span>
          </div>`;
      }).join('')}</div>
    </section>`;
  }).join('') || `<div class="empty">${esc(t('common.none'))}</div>`;
}

export function updateChannelValues(root, channels) {
  for (const c of channels) {
    const el = root.querySelector(`.ch[data-ch="${CSS.escape(c.id)}"] .vl`);
    if (el) {
      el.textContent = fmt(c.value);
      el.classList.toggle('dim', typeof c.value === 'number' && Math.abs(c.value) < 1e-9);
    }
  }
}

// ───────────────────────────────────────────── lower left: model panel
export function renderModelPane(root, assets, state, { selectedModel }) {
  const ds = assets?.datasets || [];
  const ms = assets?.models || [];
  const vmap = new Map((assets?.validations || []).filter(Boolean).map((v) => [v.model, v]));
  const active = assets?.deploy?.active;
  const counts = assets?.counts || {};

  const stage = (id) =>
    `<button class="btn tiny" data-job="${id}">${esc(t('stage.' + id))}</button>`;

  root.innerHTML = `
    <div class="pane-sec">
      <h4>pipeline</h4>
      <div class="stage-grid">
        ${stage('acquire')}${stage('compress')}
        ${stage('transfer')}${stage('dataset')}
        ${stage('train')}${stage('validate')}
        ${stage('deploy')}${stage('pipeline')}
      </div>
      <div class="kv" style="margin-top:7px">
        <dt>${esc(t('pipeline.counts'))}</dt>
        <dd class="num">${counts.raw ?? 0} / ${counts.bundles ?? 0} / ${counts.center ?? 0}</dd>
      </div>
    </div>

    <div class="pane-sec">
      <h4>${esc(t('train.dataset'))} (${ds.length})</h4>
      ${ds.length ? ds.slice(-4).reverse().map((d) => `
        <div class="list-row"><span class="nm">${esc(d.name)}</span>
          <span class="tag">${d.windows}w</span></div>`).join('')
        : `<div class="empty">${esc(t('common.none'))}</div>`}
    </div>

    <div class="pane-sec">
      <h4>${esc(t('panel.models'))} (${ms.length})</h4>
      ${ms.length ? ms.slice(-6).reverse().map((m) => {
        const v = vmap.get(m.name);
        const isActive = active && active.model === m.name;
        const tag = v ? (v.ok ? `<span class="tag ok">${esc(t('deploy.pass'))}</span>`
                              : `<span class="tag err">${esc(t('deploy.fail'))}</span>`) : '';
        return `<div class="list-row${selectedModel === m.name ? ' sel' : ''}" data-model="${esc(m.name)}">
          <span class="nm">${esc(m.name)}</span>
          <span class="tag">MAE ${fmt(m.val_mae, 3)}</span>${tag}
          ${isActive ? `<span class="tag live">LIVE</span>` : ''}
        </div>`;
      }).join('') : `<div class="empty">${esc(t('common.none'))}</div>`}
    </div>`;
}

// ───────────────────────────────────────────── right: inspector
export function renderInspector(root, ctx) {
  const { selection, channel, state, config, assets } = ctx;
  if (selection?.type === 'channel' && channel) return root.innerHTML = inspChannel(channel);
  if (selection?.type === 'model') return root.innerHTML = inspModel(selection.name, assets);
  if (selection?.type === 'scene') return root.innerHTML = inspScene(selection.hit, state);
  root.innerHTML = inspOverview(state, config);
}

function kv(rows) {
  return `<dl class="kv">${rows.map(([k, v, num]) =>
    `<dt>${esc(k)}</dt><dd class="${num ? 'num' : ''}">${esc(v)}</dd>`).join('')}</dl>`;
}

function inspChannel(c) {
  const meta = c.meta || {};
  const hist = c.history || [];
  return `
    <div class="insp-sec">
      <p class="insp-title">${esc(pick(c.label, c.id))}</p>
      <p class="insp-sub">${esc(c.id)}</p>
      <div style="margin-top:9px">
        <span class="big-val">${esc(fmt(c.value, 3))}</span>
        <span class="big-unit">${esc(c.unit || '')}</span>
      </div>
      ${hist.length > 1 ? sparkline(hist) : ''}
    </div>
    <div class="insp-sec">
      <h4>channel</h4>
      ${kv([
        [t('common.unit'), c.unit || '–'],
        ['rate', `${c.rate_hz} Hz`, true],
        ['group', t(GROUP_KEY[c.group] || c.group, c.group)],
        ['kind', c.kind],
        ['samples', hist.length, true],
      ])}
    </div>
    ${Object.keys(meta).length ? `<div class="insp-sec"><h4>metadata</h4>
      ${kv(Object.entries(meta).map(([k, v]) => [k, fmt(v, 3), typeof v === 'number']))}</div>` : ''}`;
}

function sparkline(vals) {
  const w = 300, h = 46, pad = 3;
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const span = (hi - lo) || 1;
  const pts = vals.map((v, i) => {
    const x = pad + (i / (vals.length - 1)) * (w - pad * 2);
    const y = h - pad - ((v - lo) / span) * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  const zeroY = (lo < 0 && hi > 0)
    ? h - pad - ((0 - lo) / span) * (h - pad * 2) : null;
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
    ${zeroY !== null ? `<line x1="0" x2="${w}" y1="${zeroY.toFixed(1)}" y2="${zeroY.toFixed(1)}"
        stroke="#2b3642" stroke-dasharray="3 3"/>` : ''}
    <polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="1.3"/>
    <text x="3" y="10" fill="#55616e" font-size="8" font-family="var(--mono)">${fmt(hi, 2)}</text>
    <text x="3" y="${h - 3}" fill="#55616e" font-size="8" font-family="var(--mono)">${fmt(lo, 2)}</text>
  </svg>`;
}

function inspModel(name, assets) {
  const m = (assets?.models || []).find((x) => x.name === name);
  const v = (assets?.validations || []).find((x) => x && x.model === name);
  if (!m) return `<div class="insp-sec"><div class="empty">${esc(t('common.none'))}</div></div>`;
  const act = v?.act_channels || [];
  return `
    <div class="insp-sec">
      <p class="insp-title">${esc(name)}</p>
      <p class="insp-sub">${esc(m.dataset || '')}</p>
    </div>
    <div class="insp-sec"><h4>training</h4>
      ${kv([
        [t('train.epochs'), `${m.epochs_run} (best ${m.best_epoch})`, true],
        [t('train.val_mae'), fmt(m.val_mae, 4), true],
        [t('train.val_r2'), fmt(m.val_r2, 4), true],
        ['params', (m.n_params || 0).toLocaleString(), true],
        [t('train.elapsed'), `${m.wall_s}s`, true],
      ])}
    </div>
    ${v ? `<div class="insp-sec"><h4>${esc(t('deploy.gate'))}</h4>
      ${v.gates.map((g) => `<div class="gate-row">
          <span>${esc(pick(g.label_i18n, g.label))}</span>
          <span class="v">${esc(fmt(g.value, 3))} ${esc(g.op)} ${esc(g.limit)}</span>
          <span class="r ${g.pass ? 'pass' : 'fail'}">${esc(g.pass ? t('deploy.pass') : t('deploy.fail'))}</span>
        </div>`).join('')}
      </div>
      <div class="insp-sec"><h4>rollout</h4>
        ${kv(Object.entries(v.rollout || {}).map(([k, val]) => [k, fmt(val, 3), true]))}
      </div>
      ${(v.per_channel_mae || []).length ? `<div class="insp-sec"><h4>per-channel MAE</h4>
        ${kv(v.per_channel_mae.map((x, i) => [act[i] || `act${i}`, fmt(x, 4), true]))}</div>` : ''}`
    : `<div class="insp-sec"><div class="empty">Not validated</div></div>`}`;
}

function inspScene(hit, state) {
  if (!hit) return inspOverview(state, null);
  const titles = { terrain: 'Terrain cloud', plan: 'Plan sector',
                   machine: 'Excavator' };
  const p = hit.point || [];
  let extra = [];
  if (hit.kind === 'plan' && state?.plan) {
    const pl = state.plan;
    extra = [
      [t('plan.sector_center'), `${fmt(pl.sector_center_deg, 1)}°`, true],
      [t('plan.sector_span'), `${fmt(pl.sector_span_deg, 1)}°`, true],
      [t('plan.radius_inner'), `${fmt(pl.radius_inner_m, 2)} m`, true],
      [t('plan.radius_outer'), `${fmt(pl.radius_outer_m, 2)} m`, true],
      [t('plan.depth'), `${fmt(pl.depth_below_surface_m, 2)} m`, true],
      [t('plan.lift'), `${fmt(pl.lift_thickness_m, 2)} m × ${pl.lifts}`, true],
      [t('plan.volume'), `${fmt(pl.planned_m3, 1)} m³`, true],
      ['remaining', `${fmt(pl.remaining_m3, 1)} m³`, true],
      [t('auto.progress'), `${fmt((pl.progress || 0) * 100, 1)} %`, true],
    ];
  } else if (hit.kind === 'machine' && state?.pose) {
    const q = state.pose;
    extra = [
      ['swing', `${fmt(q.swing_deg, 2)}°`, true], ['boom', `${fmt(q.boom_deg, 2)}°`, true],
      ['arm', `${fmt(q.arm_deg, 2)}°`, true], ['bucket', `${fmt(q.bucket_deg, 2)}°`, true],
      ['tip', fmt(q.tip, 2), true],
      ['bucket fill', `${fmt(state.machine.bucket_fill_m3, 3)} m³`, true],
      ['resistance', `${fmt(state.machine.soil_resistance_kn, 1)} kN`, true],
    ];
  }
  return `
    <div class="insp-sec">
      <p class="insp-title">${esc(titles[hit.kind] || hit.kind)}</p>
      <p class="insp-sub">pick @ ${esc(fmt(hit.distance, 1))} m</p>
    </div>
    <div class="insp-sec"><h4>point</h4>
      ${kv([['x', `${fmt(p[0], 3)} m`, true], ['y', `${fmt(p[1], 3)} m`, true],
            ['z', `${fmt(p[2], 3)} m`, true]])}
    </div>
    ${extra.length ? `<div class="insp-sec"><h4>properties</h4>${kv(extra)}</div>` : ''}`;
}

function inspOverview(state, config) {
  if (!state) return `<div class="insp-sec"><div class="empty">${esc(t('common.loading'))}…</div></div>`;
  const v = state.volume || {};
  const c = state.control || {};
  const s = state.safety || {};
  const cfg = config || {};
  return `
    <div class="insp-sec">
      <p class="insp-title">${esc(cfg.site?.[lang() === 'ko' ? 'name_ko' : 'name_en'] || 'site')}</p>
      <p class="insp-sub">${esc(cfg.machine?.id || '')} · ${esc(cfg.edge?.device || '')}</p>
    </div>
    <div class="insp-sec"><h4>${esc(t('sim.source'))}</h4>
      ${kv([
        [t('sim.source'), t('sim.source.virtual')],
        [t('sim.simtime'), `${fmt(state.t, 1)} s`, true],
        ['frame', state.frame, true],
        [t('sim.speed'), `${state.speed}×`, true],
        ['phase', state.operator?.phase || '–'],
        ['cycle', state.operator?.cycle ?? 0, true],
      ])}
    </div>
    <div class="insp-sec"><h4>${esc(t('link.volume'))}</h4>
      ${kv([
        ['raw', `${fmt(v.raw_gb_per_day, 1)} GB/day`, true],
        ['compressed', `${fmt(v.compressed_gb_per_day, 1)} GB/day`, true],
        ['ratio', `×${fmt(v.ratio, 2)}`, true],
        ['bytes/s', fmt(v.bytes_per_s, 0), true],
      ])}
    </div>
    <div class="insp-sec"><h4>${esc(t('auto.mode'))}</h4>
      ${kv([
        [t('auto.mode'), c.mode === 'autonomous' ? t('auto.autonomous') : t('auto.manual')],
        ['blend', fmt(c.blend, 2), true],
        [t('auto.latency'), c.inference_ms_p99 != null
          ? `p99 ${fmt(c.inference_ms_p99, 2)} / ${fmt(c.budget_ms, 0)} ms` : '–', true],
        [t('deploy.active'), state.deploy?.active?.model || t('common.none')],
      ])}
    </div>
    <div class="insp-sec"><h4>safety</h4>
      ${kv([
        [t('auto.estop'), s.estop ? 'TRIPPED' : 'clear'],
        [t('auto.deadman'), s.deadman ? 'held' : 'released'],
        ['geofence', s.geofence_ok ? 'ok' : 'exit'],
        ['stall', s.stall ? 'guard' : 'ok'],
        ['link', s.link_ok ? t('link.online') : t('link.offline')],
      ])}
    </div>
    <div class="insp-sec"><h4>machine</h4>
      ${kv([
        ['bucket fill', `${fmt(state.machine?.bucket_fill_m3, 3)} m³`, true],
        ['resistance', `${fmt(state.machine?.soil_resistance_kn, 1)} kN`, true],
        ['pump', `${fmt(state.machine?.pressures?.p_pump, 1)} bar`, true],
        ['engine', `${fmt(state.machine?.engine_rpm, 0)} rpm`, true],
        ['dug total', `${fmt(state.machine?.dug_volume_m3, 2)} m³`, true],
      ])}
    </div>`;
}

// ───────────────────────────────────────────── bottom: log
export function appendLogs(root, records, filters, max = 400) {
  const frag = document.createDocumentFragment();
  for (const r of records) {
    if (!filters[r.level]) continue;
    const d = new Date(r.ts * 1000);
    const div = document.createElement('div');
    div.className = `lg ${r.level}`;
    div.dataset.level = r.level;
    div.innerHTML =
      `<span class="ts">${d.toTimeString().slice(0, 8)}</span>` +
      `<span class="lv">${esc(r.level.toUpperCase())}</span>` +
      `<span class="st">${esc(r.stage)}</span>` +
      `<span class="ms">${esc(r.message)}</span>`;
    frag.appendChild(div);
  }
  if (!frag.childNodes.length) return;
  const atBottom = root.scrollHeight - root.scrollTop - root.clientHeight < 40;
  root.appendChild(frag);
  while (root.childElementCount > max) root.removeChild(root.firstElementChild);
  if (atBottom) root.scrollTop = root.scrollHeight;
}

export function applyLogFilters(root, filters) {
  root.querySelectorAll('.lg').forEach((el) => {
    el.style.display = filters[el.dataset.level] ? '' : 'none';
  });
}
