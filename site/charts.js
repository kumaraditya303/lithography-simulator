"use strict";
// Charts shared by index.html, jax.html and torch.html. Colours are the names
// of CSS variables set by each page.
const Charts = (() => {
  const node = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const number = value => value < 100 ? value.toFixed(1) : Math.round(value).toLocaleString("en");
  const time = value => value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`;
  const times = value => `${value.toFixed(1)}×`;

  // Tooltip with the exact time, on hover and on keyboard focus.
  const tip = node("div", "chart-tip");
  tip.hidden = true;
  tip.setAttribute("aria-hidden", "true");
  document.body.append(tip);
  function show(value, name, x, y) {
    tip.replaceChildren(node("b", "", value), node("span", "", name));
    tip.hidden = false;
    tip.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - tip.offsetWidth - 8))}px`;
    tip.style.top = `${Math.max(8, y - tip.offsetHeight - 12)}px`;
  }
  const hide = () => { tip.hidden = true; };
  addEventListener("scroll", hide, {passive: true});

  // Bars for one case. The first series is the baseline and is labelled with
  // its time. The others are labelled with their speedup over it.
  // series: [{name, color, value, label?}]
  function barCase({title, description, series, max}) {
    const row = node("div", "case"), track = node("div", "track");
    const base = series[0].value;
    series.forEach(({name, color, value, label}, i) => {
      const line = node("div", "bar-row"), bar = node("div", "bar");
      const percent = v => `${100 * v / max}%`;
      bar.style.width = percent(value);
      bar.style.background = `var(--${color})`;
      line.append(bar);
      const exact = `${number(value)} ms`;
      const text = node("span", i ? "bar-label" : "bar-label base", i ? label ?? times(base / value) : time(value));
      text.style.left = percent(value);
      line.append(text);
      line.tabIndex = 0;
      line.setAttribute("role", "img");
      line.setAttribute("aria-label", `${title}, ${name}: ${exact}${i ? `, ${text.textContent} faster` : ""}`);
      line.addEventListener("pointermove", event => show(exact, name, event.clientX, event.clientY));
      line.addEventListener("pointerleave", hide);
      line.addEventListener("focus", () => {
        if (!line.matches(":focus-visible")) return;
        const box = bar.getBoundingClientRect();
        show(exact, name, box.left, box.top);
      });
      line.addEventListener("blur", hide);
      track.append(line);
    });
    row.append(node("div", "case-name", title));
    if (description) row.append(node("div", "case-desc", description));
    row.append(track);
    return row;
  }

  // The two bars under a large speedup. The slower one is full width.
  function pairBars(stat, series) {
    const max = Math.max(...series.map(s => s.value)), pair = node("div", "pair-bars");
    pair.setAttribute("role", "img");
    pair.setAttribute("aria-label", series.map(s => `${s.name}: ${number(s.value)} ms`).join(", "));
    for (const {name, color, value} of series) {
      const bar = node("i");
      bar.style.width = `${100 * value / max}%`;
      bar.style.background = `var(--${color})`;
      pair.append(node("span", "", name), bar);
    }
    stat.append(pair);
  }

  // Elements with data-squares="6" or data-squares="6/23"
  for (const element of document.querySelectorAll("[data-squares]")) {
    const [filled, total = filled] = element.dataset.squares.split("/").map(Number);
    element.classList.add("squares");
    element.setAttribute("aria-hidden", "true");
    for (let i = 0; i < total; i++) element.append(node("i", i < filled ? "" : "missing"));
  }

  // One stacked bar per environment, for its size on disk, under a legend.
  // rows: [{name, description, install_size}], with install_size from
  // docs/data. colors: the CSS variable of each part, in the order drawn.
  // Parts under 1 MB are left out.
  const size = mb => mb >= 999.5 ? `${(mb / 1000).toFixed(1)} GB` : `${Math.round(mb)} MB`;
  const sizeParts = (rows, colors) => Object.keys(colors).filter(part => rows.some(r => r.install_size.parts.some(p => p.name === part && p.mb >= 1)));
  function sizeBars(container, rows, colors) {
    const names = sizeParts(rows, colors), legend = node("div", "legend"), bars = node("div", "bars");
    const max = Math.max(...rows.map(r => r.install_size.total_mb));
    for (const name of names) {
      const item = node("span"), swatch = node("span", "swatch");
      swatch.style.background = `var(--${colors[name]})`;
      item.append(swatch, name);
      legend.append(item);
    }
    for (const {name, description, install_size: {total_mb: total, parts}} of rows) {
      const row = node("div", "case"), track = node("div", "track"), line = node("div", "bar-row"), stack = node("div", "stack");
      const drawn = names.map(part => parts.find(p => p.name === part)).filter(p => p && p.mb >= 1);
      stack.style.width = `${100 * total / max}%`;
      for (const part of drawn) {
        const segment = node("i");
        segment.style.flexGrow = part.mb;
        segment.style.background = `var(--${colors[part.name]})`;
        segment.addEventListener("pointermove", event => show(size(part.mb), `${part.name}, ${name}`, event.clientX, event.clientY));
        stack.append(segment);
      }
      const text = node("span", "bar-label", size(total));
      text.style.left = stack.style.width;
      line.append(stack, text);
      line.tabIndex = 0;
      line.setAttribute("role", "img");
      line.setAttribute("aria-label", `${name}: ${size(total)} on disk. ${drawn.map(p => `${p.name} ${size(p.mb)}`).join(", ")}`);
      line.addEventListener("pointerleave", hide);
      line.addEventListener("focus", () => {
        if (!line.matches(":focus-visible")) return;
        const box = stack.getBoundingClientRect();
        show(size(total), name, box.left, box.top);
      });
      line.addEventListener("blur", hide);
      track.append(line);
      row.append(node("div", "case-name", name));
      if (description) row.append(node("div", "case-desc", description));
      row.append(track);
      bars.append(row);
    }
    container.append(legend, bars);
  }
  // The same sizes as a table: one row per environment, one column per part.
  function sizeTable(table, rows, colors) {
    const names = sizeParts(rows, colors), head = node("tr"), body = node("tbody");
    for (const text of ["Environment", "Packages", ...names.map(name => `${name} (MB)`), "Total (MB)"]) head.append(node("th", "", text));
    for (const {name, install_size: {packages, total_mb: total, parts}} of rows) {
      const tr = node("tr"), mb = part => parts.find(p => p.name === part)?.mb;
      for (const text of [name, packages, ...names.map(part => mb(part) >= 1 ? Math.round(mb(part)).toLocaleString("en") : "–"), Math.round(total).toLocaleString("en")]) tr.append(node("td", "", text));
      body.append(tr);
    }
    const thead = node("thead");
    thead.append(head);
    table.append(thead, body);
  }

  return {barCase, pairBars, times, size, sizeBars, sizeTable};
})();

// The scipy, CPU and GPU times of a backend, from jax-data.js or torch-data.js.
// scipy does not use the GPU, so it could be taken from either environment.
// Per image it is taken from the CPU one, and for the sweep from sweepBase.
function backendTimes(data, key, name, gpuEnv, sweepBase) {
  const imageOf = (env, size) => data.per_image.results.find(r => r.environment === env && r.size === size);
  const sweepOf = (env, library) => data.focus_sweep.results.find(r => r.environment === env && r.pipeline === `${library} modes, ${library} propagation`);
  return {
    image: size => ({
      scipy: imageOf("cpu", size).scipy,
      cpu: imageOf("cpu", size)[key],
      gpu: imageOf(gpuEnv, size)[key],
      cpuRange: imageOf("cpu", size)[`${key}_range`],
    }),
    sweep: {
      scipy: sweepOf(sweepBase, "SciPy").sweep,
      cpu: sweepOf("cpu", name).sweep,
      gpu: sweepOf(gpuEnv, name).sweep,
      cpuRange: sweepOf("cpu", name).sweep_range,
    },
  };
}
// scipy is taken from the GPU environment for JAX's sweep, where it was
// faster, so the speedups are the lower ones. For PyTorch it is the CPU
// environment, as in docs/pytorch.md.
const jaxTimes = () => backendTimes(JAX, "jax", "JAX", "cuda13", "cuda13");
const torchTimes = () => backendTimes(TORCH, "torch", "PyTorch", "cu134", "cpu");
