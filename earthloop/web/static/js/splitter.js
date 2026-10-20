// Panel resize splitters. They drive the CSS variables (--left-w etc.) directly.
const VARS = {
  left:   { v: '--left-w',   axis: 'x', min: 200, max: 560, sign: +1 },
  right:  { v: '--right-w',  axis: 'x', min: 220, max: 620, sign: -1 },
  bottom: { v: '--bottom-h', axis: 'y', min: 90,  max: 520, sign: -1 },
};

const KEY = 'earthloop.layout';

function readVar(name) {
  return parseFloat(getComputedStyle(document.documentElement).getPropertyValue(name)) || 0;
}

function save() {
  const out = {};
  for (const k of Object.keys(VARS)) out[k] = readVar(VARS[k].v);
  try { localStorage.setItem(KEY, JSON.stringify(out)); } catch { /* private browsing */ }
}

export function restoreLayout(defaults = {}) {
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(KEY) || 'null'); } catch { saved = null; }
  const src = saved || defaults;
  for (const [k, cfg] of Object.entries(VARS)) {
    const v = src[k];
    if (typeof v === 'number' && isFinite(v)) {
      document.documentElement.style.setProperty(cfg.v, Math.round(v) + 'px');
    }
  }
}

export function initSplitters(onResize) {
  document.querySelectorAll('[data-split]').forEach((el) => {
    const key = el.getAttribute('data-split');
    const cfg = VARS[key];
    if (!cfg) return;
    el.addEventListener('pointerdown', (ev) => {
      ev.preventDefault();
      el.setPointerCapture(ev.pointerId);
      const start = cfg.axis === 'x' ? ev.clientX : ev.clientY;
      const base = readVar(cfg.v);
      document.body.style.cursor = cfg.axis === 'x' ? 'col-resize' : 'row-resize';
      document.body.style.userSelect = 'none';

      const move = (e) => {
        const now = cfg.axis === 'x' ? e.clientX : e.clientY;
        const next = Math.min(cfg.max, Math.max(cfg.min, base + cfg.sign * (now - start)));
        document.documentElement.style.setProperty(cfg.v, Math.round(next) + 'px');
        onResize?.();
      };
      const up = (e) => {
        el.releasePointerCapture(ev.pointerId);
        el.removeEventListener('pointermove', move);
        el.removeEventListener('pointerup', up);
        document.body.style.cursor = '';
        document.body.style.userSelect = '';
        save();
        onResize?.();
      };
      el.addEventListener('pointermove', move);
      el.addEventListener('pointerup', up);
    });
    el.addEventListener('dblclick', () => {
      document.documentElement.style.removeProperty(cfg.v);
      save(); onResize?.();
    });
  });
}
