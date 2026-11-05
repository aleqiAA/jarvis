const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const code = scripts[scripts.length - 1];
function El(id) {
  const e = { id, options: [], selectedIndex: 0, style: {}, children: [], textContent: '', onchange: null };
  Object.defineProperty(e, 'value', { get() { return this.options.length ? this.options[this.selectedIndex].value : ''; },
                                      set(v) { const i = this.options.findIndex(o => o.value === v); if (i >= 0) this.selectedIndex = i; } });
  Object.defineProperty(e, 'innerHTML', { get() { return ''; }, set(v) { this.options = []; this.children = []; this.selectedIndex = 0; } });
  e.appendChild = function (c) { if (c.tag === 'option') this.options.push(c); else this.children.push(c); };
  return e;
}
const els = {};
const document = { getElementById(id) { return els[id] || (els[id] = El(id)); },
                   createElement(tag) { return { tag, value: '', text: '', textContent: '' }; } };
const calls = { react: [], purge: 0 };
const Plotly = { react(div, traces, layout) { calls.react.push({ traces, layout }); }, purge() { calls.purge++; } };
const ctx = vm.createContext({ document, Plotly, console });
vm.runInContext(code, ctx);
const UI = vm.runInContext('UI', ctx), SPECS = vm.runInContext('SPECS', ctx);
let combos = 0, errors = [], kinds = {};
function cart(arr) { return arr.reduce((a, b) => a.flatMap(x => b.map(y => [...x, y])), [[]]); }
for (const t of UI._order) {
  document.getElementById('type').value = t;
  document.getElementById('type').onchange();
  const ctl = UI[t].controls;
  const lists = ctl.map(c => c.options.map(o => o[0]));
  for (const combo of (lists.length ? cart(lists) : [[]])) {
    combo.forEach((v, i) => { document.getElementById('c' + i).value = v; });
    const before = calls.react.length;
    try { vm.runInContext('draw()', ctx); } catch (e) { errors.push(t + '|' + combo.join('|') + ': ' + e.message); continue; }
    combos++;
    if (calls.react.length === before) errors.push('no chart drawn for ' + t + '|' + combo.join('|'));
    else { const sp = SPECS[[t, ...combo].join('|')]; kinds[sp.kind] = (kinds[sp.kind] || 0) + 1;
           if (!calls.react[calls.react.length - 1].traces.length) errors.push('empty traces for ' + t + '|' + combo.join('|')); }
  }
}
console.log(JSON.stringify({ combos, purged: calls.purge, errors: errors.slice(0, 5), error_count: errors.length, kinds, types: UI._order }));
