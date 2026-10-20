// KO/EN switching. Holds the full table from the server and switches on the client.
let TABLE = {};
let LANG = 'en';
const listeners = new Set();

export function initI18n(table, lang) {
  TABLE = table || {};
  LANG = lang || 'en';
  document.documentElement.lang = LANG;
}

export function t(key, fallback) {
  const e = TABLE[key];
  if (!e) return fallback !== undefined ? fallback : key;
  return e[LANG] || e.ko || key;
}

export function lang() { return LANG; }

export function setLang(l) {
  LANG = l;
  document.documentElement.lang = l;
  applyDom();
  listeners.forEach((fn) => fn(l));
}

export function toggleLang() { setLang(LANG === 'ko' ? 'en' : 'ko'); return LANG; }

export function onLangChange(fn) { listeners.add(fn); return () => listeners.delete(fn); }

export function applyDom(root = document) {
  root.querySelectorAll('[data-i18n]').forEach((el) => {
    const k = el.getAttribute('data-i18n');
    const v = t(k, null);
    if (v !== null) el.textContent = v;
  });
}

// Pick the {ko, en} label inside an object for the current language.
export function pick(label, fallback = '') {
  if (!label) return fallback;
  if (typeof label === 'string') return label;
  return label[LANG] || label.ko || label.en || fallback;
}
