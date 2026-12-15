// "How it learns" tab: a leaderboard, then one page per player explaining its approach, with live
// views of the current board (taken from the Play tab), the learned networks and their training curves.
(() => {
const MODELS = {
  overview: { name: "Leaderboard", sub: "who beats whom" },
  "search+value": { name: "Search + value net", sub: "the strongest: both combined" },
  search: { name: "Deep search", sub: "looks ~10 moves ahead" },
  value: { name: "Value network", sub: "learned, judges positions" },
  dqn: { name: "DQN", sub: "learned, scores moves" },
  minimax: { name: "Minimax", sub: "short search, nothing learned" },
  greedy: { name: "Greedy", sub: "one-move rule" },
  random: { name: "Random", sub: "the floor" },
};
const COLORS = { random: "var(--s1)", greedy: "var(--s2)", minimax2: "var(--s3)", minimax4: "var(--s4)" };
const NICE = { dqn: "DQN", random: "Random", greedy: "Greedy", minimax2: "Minimax (2)", minimax4: "Minimax (4)",
               search: "Deep search", value: "Value network", "search+value": "Search + value net" };
const SHORT_GROUP = { "seeds / 12": "seeds", "holds 1 or 2": "pits with 1–2", "empty": "empty pits",
                      "captures if played now / 10": "captures now" };
let current = "overview";
const info = {};                 // dqn, value, baselines, tournament (fetched once)
const el = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pct = (v) => `${Math.round(v * 100)}%`;
const sign = (v, d = 2) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}`;

// ------------------------------------------------------------------ the position being explained
function position() {
  // the live game from the Play tab (globals in index.html); the opening position if it has ended
  const fresh = { board: Array(12).fill(4), scores: [0, 0], to_move: 0, moves_since_capture: 0 };
  if (typeof state === "undefined" || !state || state.done) return { s: fresh, live: false };
  return { s: state, live: true };
}
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function moverName(s, p) {
  if (typeof human === "undefined") return p === 0 ? "Player 1" : "Player 2";
  return p === human ? "You" : "Opponent";
}
function miniBoard(s, note) {
  // drawn from the point of view of the player to move, like the networks see it
  const p = s.to_move, mine = s.board.slice(6 * p, 6 * p + 6), theirs = s.board.slice(6 * (1 - p), 6 * (1 - p) + 6);
  return `<div class="mini">
    <div class="cap"><span>their pits 6 ← 1</span><span>captured ${s.scores[1 - p]}</span></div>
    <div class="r">${theirs.slice().reverse().map((n) => `<span>${n}</span>`).join("")}</div>
    <div class="r">${mine.map((n) => `<span>${n}</span>`).join("")}</div>
    <div class="cap"><span>my pits 1 → 6</span><span>captured ${s.scores[p]}</span></div>
  </div><div class="mini-note">${note}</div>`;
}
function positionNote(pos) {
  const who = moverName(pos.s, pos.s.to_move);
  return pos.live ? `Current board from the Play tab. "My" = the player to move (${who}).`
                  : `Opening position (start a game in the Play tab to explain your own positions).`;
}
function lineOfPlay(line, mover) {
  return line.map((m) => `<span class="${m.player === mover ? "me" : ""}">${m.player === mover ? "me" : "them"}: pit ${m.pit}</span>`).join(" → ");
}

function lineChart(host, { x, series, yMin = 0, yMax, fmt = (v) => v, ref, height = 200, xName = "games" }) {
  host.innerHTML = "";
  const W = Math.max(host.clientWidth, 260), H = height;
  const multi = series.length > 1;
  const m = { l: 44, r: multi ? 92 : 14, t: 10, b: 26 };
  const vals = series.flatMap((s) => s.values).filter((v) => v != null);
  const top = yMax ?? Math.max(...vals) * 1.1, bot = yMin ?? Math.min(...vals);
  const X = (i) => m.l + ((x[i] - x[0]) / Math.max(1, x[x.length - 1] - x[0])) * (W - m.l - m.r);
  const Y = (v) => m.t + (1 - (v - bot) / (top - bot)) * (H - m.t - m.b);
  let svg = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img">`;
  for (let k = 0; k <= 4; k++) {
    const v = bot + ((top - bot) * k) / 4, y = Y(v);
    svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}" stroke="var(--grid)"/>`;
    svg += `<text x="${m.l - 6}" y="${y + 4}" text-anchor="end">${fmt(v)}</text>`;
  }
  const xt = 4;
  for (let k = 0; k <= xt; k++) {
    const i = Math.round(((x.length - 1) * k) / xt);
    svg += `<text x="${X(i)}" y="${H - 6}" text-anchor="middle">${x[i].toLocaleString()}</text>`;
  }
  if (ref != null) svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(ref)}" y2="${Y(ref)}" stroke="#b9ab98" stroke-dasharray="4 4"/>`;
  for (const s of series) {
    const d = s.values.map((v, i) => (v == null ? "" : `${i && s.values[i - 1] != null ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`)).join("");
    svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  }
  if (multi) {           // direct labels at line ends, nudged apart so they never collide
    const ends = series.map((s) => ({ s, y: Y(s.values[s.values.length - 1]) })).sort((a, b) => a.y - b.y);
    for (let k = 1; k < ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 13);
    for (const e of ends) svg += `<text class="lbl" x="${W - m.r + 8}" y="${e.y + 4}">${esc(e.s.name)}</text>`;
  }
  svg += `<line class="xh" y1="${m.t}" y2="${H - m.b}" stroke="#8a7b6a" stroke-width="1" visibility="hidden"/>`;
  svg += series.map((s, k) => `<circle class="dot${k}" r="4" fill="${s.color}" stroke="#fff" stroke-width="2" visibility="hidden"/>`).join("");
  svg += `<rect class="hit" x="${m.l}" y="0" width="${W - m.l - m.r}" height="${H}" fill="transparent"/></svg>`;
  if (multi) host.insertAdjacentHTML("beforeend", `<div class="legend">${series.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("")}</div>`);
  host.insertAdjacentHTML("beforeend", svg + `<div class="tip"></div>`);
  const root = host.querySelector("svg"), tip = host.querySelector(".tip"), xh = root.querySelector(".xh");
  const hide = () => { tip.style.display = "none"; xh.setAttribute("visibility", "hidden"); series.forEach((_, k) => root.querySelector(".dot" + k).setAttribute("visibility", "hidden")); };
  root.querySelector(".hit").addEventListener("pointermove", (ev) => {
    const r = root.getBoundingClientRect(), px = ((ev.clientX - r.left) / r.width) * W;
    let i = 0; x.forEach((_, j) => { if (Math.abs(X(j) - px) < Math.abs(X(i) - px)) i = j; });
    xh.setAttribute("x1", X(i)); xh.setAttribute("x2", X(i)); xh.setAttribute("visibility", "visible");
    series.forEach((s, k) => {
      const c = root.querySelector(".dot" + k);
      if (s.values[i] == null) return c.setAttribute("visibility", "hidden");
      c.setAttribute("cx", X(i)); c.setAttribute("cy", Y(s.values[i])); c.setAttribute("visibility", "visible");
    });
    tip.innerHTML = `<div style="color:var(--muted);margin-bottom:2px">${x[i].toLocaleString()} ${xName}</div>` + series.map((s) =>
      `<div class="row">${multi ? `<i style="background:${s.color}"></i>` : ""}<b>${s.values[i] == null ? "–" : fmt(s.values[i])}</b> ${multi ? esc(s.name) : ""}</div>`).join("");
    tip.style.display = "block";
    const hr = host.getBoundingClientRect(), left = r.left - hr.left + (X(i) / W) * r.width;
    tip.style.left = `${left + 14 + tip.offsetWidth > hr.width ? left - 14 - tip.offsetWidth : left + 14}px`;
    tip.style.top = `${r.top - hr.top + 6}px`;
  });
  root.querySelector(".hit").addEventListener("pointerleave", hide);
}


// ------------------------------------------------------------------ results tables
function wlBar(r) {
  return `<span class="wl"><i style="width:${r.win * 100}%;background:#2f7d4f"></i><i style="width:${r.draw * 100}%;background:#c9bba6"></i><i style="width:${r.loss * 100}%;background:#b23a3a"></i></span>`;
}
function allResults() {
  // every recorded match, as {player, opponent, win, draw, loss, seeds, games, source}
  const rows = [];
  for (const r of info.tournament?.results || []) rows.push({ ...r, source: `tournament, ${info.tournament.seconds}s/move` });
  for (const r of info.baselines || []) rows.push({ ...r, opp_seeds: null, source: "baselines" });
  for (const [who, key] of [["dqn", "dqn"], ["value", "value"]])
    for (const [opp, r] of Object.entries(info[key]?.eval || {})) rows.push({ player: who, opponent: opp, ...r, opp_seeds: null, source: "after training" });
  return rows;
}
function resultsFor(names) {
  const rows = [];
  for (const r of allResults()) {
    if (names.includes(r.player)) rows.push({ me: r.player, opp: r.opponent, ...r });
    else if (names.includes(r.opponent)) rows.push({ me: r.opponent, opp: r.player, ...r, win: r.loss, loss: r.win, seeds: r.opp_seeds, opp_seeds: r.seeds });
  }
  return rows;
}
function resultsTable(rows) {
  if (!rows.length) return `<p class="hint">No results recorded yet.</p>`;
  return `<table class="res"><thead><tr><th>Player</th><th>Against</th><th class="num">Win</th><th class="num">Draw</th><th class="num">Loss</th><th></th><th class="num" title="average seeds this player captured">Avg seeds</th><th class="num">Games</th><th>Source</th></tr></thead><tbody>${
    rows.map((r) => `<tr><td>${NICE[r.me] || r.me}</td><td>${NICE[r.opp] || r.opp}</td><td class="num">${pct(r.win)}</td><td class="num">${pct(r.draw)}</td><td class="num">${pct(r.loss)}</td><td>${wlBar(r)}</td><td class="num">${r.seeds == null ? "–" : r.seeds.toFixed(1)}</td><td class="num">${r.games}</td><td style="color:var(--muted);font-size:12px">${r.source}</td></tr>`).join("")
  }</tbody></table>`;
}

// ------------------------------------------------------------------ shared pieces for the learned networks
function featureTable(x, names) {
  const nGroups = (x.length - 3) / 12;
  const groups = Array.from({ length: nGroups }, (_, g) => names[g * 12].split(": ")[1]);
  const shade = (v) => `background: rgba(37,125,224,${(Math.min(1, Math.abs(v)) * 0.55).toFixed(2)})`;
  let h = `<table class="feat"><thead><tr><th></th>${[1, 2, 3, 4, 5, 6].map((k) => `<th>my ${k}</th>`).join("")}<th class="gap"></th>${[1, 2, 3, 4, 5, 6].map((k) => `<th>their ${k}</th>`).join("")}</tr></thead><tbody>`;
  groups.forEach((g, gi) => {
    h += `<tr><th>${esc(g)}</th>`;
    for (let i = 0; i < 12; i++) {
      const v = x[gi * 12 + i], name = names[gi * 12 + i];
      if (i === 6) h += `<td class="gap"></td>`;
      h += `<td style="${shade(v)}" title="${esc(name)} = ${v}">${+v.toFixed(2)}</td>`;
    }
    h += `</tr>`;
  });
  const n = x.length;
  h += `</tbody></table><div class="scalars">${[n - 3, n - 2, n - 1].map((i) => `<span title="${esc(names[i])}">${esc(names[i])}: <b>${x[i].toFixed(2)}</b></span>`).join("")}</div>`;
  return h;
}

function networkSvg(e) {
  const nIn = e.layers[0], single = e.layers[e.layers.length - 1] === 1;
  const W = 1000, H = Math.max(600, nIn * 12 + 80), cols = [190, 440, 650, 790], top = 46, bottom = H - 24;
  const ys = (n) => Array.from({ length: n }, (_, i) => (n === 1 ? (top + bottom) / 2 : top + ((bottom - top) * i) / (n - 1)));
  const pos = e.shown.map((s, k) => ys(s.length).map((y) => [cols[k], y]));
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="min-width:760px">`;
  e.contrib.forEach((m, k) => {                       // edges: strongest contributions only
    const all = [];
    m.forEach((row, i) => row.forEach((c, j) => { if (c !== 0) all.push([Math.abs(c), c, i, j]); }));
    all.sort((a, b) => b[0] - a[0]);
    const keep = all.slice(0, k === e.contrib.length - 1 ? (single ? 14 : 50) : 70), mx = keep.length ? keep[0][0] : 1;
    for (const [a, c, i, j] of keep.reverse()) {
      const [x1, y1] = pos[k][i], [x2, y2] = pos[k + 1][j];
      svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c > 0 ? "var(--pos)" : "var(--neg)"}" stroke-opacity="${(0.15 + 0.7 * a / mx).toFixed(2)}" stroke-width="${(0.6 + 2.4 * a / mx).toFixed(2)}"/>`;
    }
  });
  e.activations.forEach((acts, k) => {                // nodes
    const mx = Math.max(1e-6, ...acts.map(Math.abs));
    const isOut = k === e.activations.length - 1;
    acts.forEach((a, i) => {
      const [x, y] = pos[k][i];
      const r = k === 0 ? 5 : isOut ? (single ? 14 : 11) : 8;
      let fill = `rgba(37,125,224,${(Math.max(0, a) / mx).toFixed(2)})`, stroke = "#8a7b6a";
      const label = k === 0 ? e.feature_names[i] : isOut ? (single ? "V" : `pit ${i + 1}`) : `hidden ${k} · neuron #${e.shown[k][i]}`;
      if (isOut && single) {
        fill = "#fff";
        svg += `<text x="${x + 22}" y="${y - 4}" style="font-size:15px;font-weight:700">V = ${sign(a)}</text>
                <text x="${x + 22}" y="${y + 14}" class="muted">how good this position is</text><text x="${x + 22}" y="${y + 30}" class="muted">for the player to move</text>`;
      } else if (isOut) {
        const legal = e.legal.includes(i);
        fill = !legal ? "#eee" : i === e.best ? "#2f7d4f" : "#fff";
        stroke = i === e.best ? "#2f7d4f" : "#8a7b6a";
        svg += `<text x="${x + 18}" y="${y + 5}" style="font-size:14px;${i === e.best ? "font-weight:700;fill:#2f7d4f" : ""}" ${legal ? "" : 'class="muted"'}>pit ${i + 1}  ${legal ? "Q = " + sign(a) : "(not legal)"}${i === e.best ? "  ← plays this" : ""}</text>`;
      }
      svg += `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="1"><title>${esc(label)} = ${a}</title></circle>`;
    });
  });
  const nGroups = (nIn - 3) / 12;                      // input group labels
  for (let g = 0; g < nGroups; g++) {
    const grp = SHORT_GROUP[e.feature_names[g * 12].split(": ")[1]] || "";
    for (const [side, off] of [["my", 0], ["their", 6]]) {
      const y0 = pos[0][g * 12 + off][1], y1 = pos[0][g * 12 + off + 5][1];
      svg += `<path d="M${cols[0] - 12},${y0} h-5 V${y1} h5" fill="none" stroke="#b9ab98"/><text x="${cols[0] - 22}" y="${(y0 + y1) / 2 + 4}" text-anchor="end">${side} ${grp}</text>`;
    }
  }
  ["my captured", "their captured", "moves w/o capture"].forEach((g, k) => {
    svg += `<text x="${cols[0] - 12}" y="${pos[0][nIn - 3 + k][1] + 4}" text-anchor="end">${g}</text>`;
  });
  const outName = single ? ["output", "1 value"] : ["output", `${e.layers[e.layers.length - 1]} Q-values`];
  const hdr = [["input", `${nIn} numbers`], ["hidden layer 1", `${e.hidden_active[0]} of ${e.layers[1]} firing`],
               ["hidden layer 2", `${e.hidden_active[1]} of ${e.layers[2]} firing`], outName];
  hdr.forEach(([a, b], k) => { svg += `<text x="${cols[k]}" y="13" text-anchor="middle" style="font-weight:600">${a}</text><text x="${cols[k]}" y="29" text-anchor="middle" class="muted">${b}</text>`; });
  [1, 2].forEach((k) => { svg += `<text x="${cols[k]}" y="${H - 2}" text-anchor="middle" class="muted">top ${e.shown[k].length} shown</text>`; });
  return svg + `</svg>`;
}

function trainingSection(n, model, opponents, extra = "") {
  const c = model.config || {};
  return `<section>
    <h3><span class="n">${n}</span>Training: what happened over ${(c.games || 0).toLocaleString()} games</h3>
    <p class="hint">Every ${(c.eval_every || 0).toLocaleString()} games training paused and the network played test games
    (no exploration) against ${opponents.map((o) => NICE[o]).join(", ")}. Hover any chart to read exact values.</p>
    <div class="chart" id="ch-win"><h4>Win rate against each opponent</h4><div class="sub">dashed line = 50%</div><div class="plot"></div></div>
    <div class="charts">
      <div class="chart" id="ch-loss"><h4>TD loss</h4><div class="sub">how far predictions are from targets</div><div class="plot"></div></div>
      <div class="chart" id="ch-eps"><h4>Exploration ε</h4><div class="sub">chance of a random move</div><div class="plot"></div></div>
      <div class="chart" id="ch-len"><h4>Moves per game</h4><div class="sub">in training games</div><div class="plot"></div></div>
    </div>${extra}
    <details class="data"><summary>Show the training data as a table</summary><div id="logtable"></div></details>
  </section>`;
}
function drawTraining(model, opponents) {
  const log = model?.log;
  if (!log || !el("ch-win")) return;
  const x = log.game;
  lineChart(el("ch-win").querySelector(".plot"), {
    x, yMin: 0, yMax: 1, ref: 0.5, fmt: pct, height: 260,
    series: opponents.filter((o) => log["win_vs_" + o]).map((o) => ({ name: "vs " + NICE[o], color: COLORS[o], values: log["win_vs_" + o] })),
  });
  lineChart(el("ch-loss").querySelector(".plot"), { x, yMin: 0, fmt: (v) => v.toFixed(3), series: [{ name: "loss", color: "var(--s1)", values: log.loss }] });
  lineChart(el("ch-eps").querySelector(".plot"), { x, yMin: 0, yMax: Math.max(...log.epsilon) > 0.5 ? 1 : 0.5, fmt: (v) => v.toFixed(2), series: [{ name: "ε", color: "var(--s1)", values: log.epsilon }] });
  lineChart(el("ch-len").querySelector(".plot"), { x, yMin: 0, fmt: (v) => Math.round(v), series: [{ name: "moves", color: "var(--s1)", values: log.moves_per_game }] });
  if (log.value_start && el("ch-v0"))
    lineChart(el("ch-v0").querySelector(".plot"), { x, yMin: null, fmt: (v) => sign(v), series: [{ name: "V", color: "var(--s1)", values: log.value_start }] });
  el("logtable").innerHTML = `<table class="res"><thead><tr><th class="num">Games</th><th class="num">ε</th><th class="num">Loss</th><th class="num">Moves/game</th>${
    opponents.map((o) => `<th class="num">Win vs ${NICE[o]}</th>`).join("")}</tr></thead><tbody>${
    x.map((g, i) => `<tr><td class="num">${g.toLocaleString()}</td><td class="num">${log.epsilon[i].toFixed(2)}</td><td class="num">${log.loss[i] == null ? "–" : log.loss[i].toFixed(4)}</td><td class="num">${log.moves_per_game[i].toFixed(0)}</td>${
      opponents.map((o) => `<td class="num">${log["win_vs_" + o] ? pct(log["win_vs_" + o][i]) : "–"}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
function settingsTable(rows) {
  return `<table class="res"><tbody>${rows.map(([k, v]) => `<tr><td style="color:var(--muted)">${k}</td><td style="white-space:normal">${v}</td></tr>`).join("")}</tbody></table>`;
}
function tiles(list) {
  return `<div class="tiles">${list.map(([v, k]) => `<div class="tile"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("")}</div>`;
}

// ------------------------------------------------------------------ leaderboard
function overviewPage() {
  const t = info.tournament;
  if (!t?.ranking) return `<h2>Leaderboard</h2><p class="lede">No tournament has been run yet. Run <code>python tournament.py</code>.</p>`;
  const names = t.ranking.map((r) => r.player);
  const cell = (a, b) => {
    if (a === b) return `<td style="background:#f3ede3"></td>`;
    const r = t.results.find((x) => x.player === a && x.opponent === b), f = t.results.find((x) => x.player === b && x.opponent === a);
    const w = r ? r.win : f ? f.loss : null, d = r ? r.draw : f ? f.draw : null;
    if (w == null) return `<td>–</td>`;
    const bg = w > 0.5 ? `rgba(47,125,79,${(w - 0.5) * 1.2})` : w < 0.5 ? `rgba(178,58,58,${(0.5 - w) * 1.2})` : "transparent";
    return `<td class="num" style="background:${bg}" title="${NICE[a] || a} vs ${NICE[b] || b}: win ${pct(w)}, draw ${pct(d)}">${pct(w)}</td>`;
  };
  return `
  <h2>Leaderboard: who beats whom</h2>
  <p class="lede">Every player played every other ${t.games_per_pair} times, taking turns to move first. Search players had
  ${t.seconds} s to think per move. A win scores 1 point and a draw ½. The table shows the share of points each player won.</p>
  <section>
    <h3>Ranking</h3>
    <div id="rank"></div>
  </section>
  <section>
    <h3>Head to head</h3>
    <p class="hint">Row player's win rate against the column player. Green = row wins more often, red = row loses more often.</p>
    <div style="overflow-x:auto"><table class="res"><thead><tr><th></th>${names.map((n) => `<th class="num">${NICE[n] || n}</th>`).join("")}</tr></thead><tbody>${
      names.map((a) => `<tr><td><b>${NICE[a] || a}</b></td>${names.map((b) => cell(a, b)).join("")}</tr>`).join("")}</tbody></table></div>
  </section>
  <section>
    <h3>What makes the difference</h3>
    <div class="tricks">
      <div><b>Looking ahead</b>Deep search checks every possible sequence about 10 moves deep. It almost never falls into a trap a human can see.</div>
      <div><b>Judging positions</b>Search has to stop somewhere. "Captured seeds so far" is a crude judge; a learned value network knows which positions <i>lead</i> to captures.</div>
      <div><b>Both together</b>Search + value net looks ahead and judges the end positions with what self-play taught it. The same recipe as AlphaZero, in miniature.</div>
    </div>
  </section>`;
}
function fillOverview() {
  const t = info.tournament;
  if (!t?.ranking || !el("rank")) return;
  // horizontal bars: share of points, one series, labelled directly
  const rows = t.ranking, W = Math.max(el("rank").clientWidth, 300), rowH = 30, lw = 170, H = rows.length * rowH + 10;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
  rows.forEach((r, i) => {
    const y = 5 + i * rowH, w = Math.max(2, (W - lw - 60) * r.score);
    svg += `<text x="${lw - 10}" y="${y + 18}" text-anchor="end" style="font-size:13px;fill:var(--ink)">${i + 1}. ${NICE[r.player] || r.player}</text>
      <rect x="${lw}" y="${y + 5}" width="${w}" height="18" rx="4" fill="${i === 0 ? "var(--accent)" : "var(--s1)"}"><title>${NICE[r.player] || r.player}: ${pct(r.score)} of points over ${r.games} games</title></rect>
      <text x="${lw + w + 8}" y="${y + 18}" style="font-size:13px;fill:var(--ink);font-weight:600">${pct(r.score)}</text>`;
  });
  el("rank").innerHTML = svg + `</svg>`;
}

// ------------------------------------------------------------------ DQN page
function dqnPage() {
  const d = info.dqn;
  if (!d?.available) return `<h2>DQN</h2><p class="lede">No trained model yet. Run <code>python dqn.py</code> first.</p>`;
  const c = d.config || {}, ev = d.eval || {};
  return `
  <h2>DQN: a Deep Q-Network that taught itself by self-play</h2>
  <p class="lede">The network looks at a board and scores each of the 6 pits: "how well will this game go for me if I sow this pit?"
  It learned those scores only by playing against itself and against two fixed teachers. Nobody told it a strategy.
  This was the first learned player; the value network improved on it.</p>
  ${tiles([[(c.games || 0).toLocaleString(), "training games"], [c.train_seconds ? Math.round(c.train_seconds / 60) + " min" : "–", "training time (CPU, numpy)"],
           [d.n_params.toLocaleString(), "learned weights"], [ev.minimax2 ? pct(ev.minimax2.win) : "–", "wins vs Minimax (2) at the end"]])}
  <section>
    <h3><span class="n">1</span>The approach</h3>
    <p class="hint">Every move of every training game goes through this loop. One network plays <b>both</b> sides: the board is always
    shown from the side of the player to move, so "my pits" and "their pits" mean the same thing whoever is playing.</p>
    <div class="pipeline">
      <div><b>See</b>Turn the board into ${d.layers[0]} numbers from the mover's side (section 2).</div>
      <div><b>Score</b>The network outputs ${d.layers[d.layers.length - 1]} Q-values, one per pit (section 3).</div>
      <div><b>Act</b>With probability ε pick a random legal pit (explore), otherwise the highest Q (exploit). ε falls from ${c.eps_start} to ${c.eps_end}.</div>
      <div><b>Reward</b><code>(my captures − their captures) / 24</code>, plus <code>±${c.win_bonus}</code> for a win or loss at the end.</div>
      <div><b>Learn</b>Nudge Q(s, a) toward the target below, on a random batch of ${c.batch} past moves.</div>
    </div>
    <div class="formula">target = r − max<sub>a′</sub> Q<sub>target</sub>(s′, a′)    if the game goes on   (s′ = the board my opponent now faces)
target = r                           if the game ended
loss   = Huber( Q(s, a) − target )</div>
    <p class="hint" style="margin:6px 0 0">Why the minus sign? In a zero-sum game the opponent's best outcome is my worst. This is the <b>negamax</b> form of
    Q-learning. In Blackjack the dealer was part of the environment; here the opponent is the agent itself.</p>
    <div class="tricks">
      <div><b>Experience replay</b>The last ${c.buffer?.toLocaleString()} moves are stored; learning samples random batches so consecutive moves don't dominate.</div>
      <div><b>Target network</b>A frozen copy computes targets and is refreshed every ${c.target_sync?.toLocaleString()} updates, so the target doesn't chase itself.</div>
      <div><b>Double DQN</b>The live network picks the opponent's best reply; the frozen one scores it. Reduces over-optimism.</div>
      <div><b>Teachers</b>${Math.round((c.teacher_frac || 0) * 100)}% of games have Greedy or Minimax (2) on one side. Q-learning is off-policy, so it learns from their moves too.</div>
      <div><b>Action masking</b>Empty pits and moves that break the starvation rule are never chosen and never used as targets.</div>
    </div>
  </section>
  <section>
    <h3><span class="n">2</span>The state: what the network sees</h3>
    <p class="hint">The raw board is turned into ${d.layers[0]} numbers. Besides the seed counts, it gets two hints that matter for
    the capture rule: which pits hold 1 or 2 (one more seed makes them capturable) and which are empty.</p>
    <div class="statewrap"><div id="net-board"></div><div id="net-features"></div></div>
  </section>
  <section>
    <h3><span class="n">3</span>Inside the network: ${d.layers.join(" → ")}</h3>
    <p class="hint">The same position flowing through the network. Each hidden layer has ${d.layers[1]} neurons (ReLU); the
    most active ones are drawn. Lines show the strongest contributions (input × weight): <span style="color:var(--pos)">orange pushes
    the next neuron up</span>, <span style="color:var(--neg)">blue pushes it down</span>. Notice how few second-layer neurons fire:
    many "died" during training, which limits what it can learn.</p>
    <div class="netwrap" id="net-svg"></div>${netKey()}
  </section>
  ${trainingSection(4, d, ["random", "greedy", "minimax2"])}
  <section>
    <h3><span class="n">5</span>Results and settings</h3>
    ${resultsTable(resultsFor(["dqn"]))}
    <div style="margin-top:14px">${settingsTable([
      ["Network", d.layers.join(" → ") + " (ReLU, Adam)"], ["Learning rate", c.lr], ["Batch size", c.batch],
      ["Replay buffer", c.buffer?.toLocaleString()], ["Learning starts after", `${c.warmup?.toLocaleString()} moves`],
      ["Update every", `${c.train_every} moves`], ["Target net refresh", `every ${c.target_sync?.toLocaleString()} updates`],
      ["ε schedule", `${c.eps_start} → ${c.eps_end} over first ${Math.round(c.eps_decay_frac * 100)}% of games`],
      ["Teacher games", pct(c.teacher_frac || 0)], ["Discount γ", "1 (every move counts equally)"]])}</div>
  </section>`;
}
function netKey() {
  return `<div class="netkey"><span><i style="background:var(--pos)"></i>positive contribution</span><span><i style="background:var(--neg)"></i>negative contribution</span>
    <span>neuron fill = how strongly it fires</span><span>hover a neuron for its value</span></div>`;
}
async function fillDqn() {
  const pos = position();
  el("net-board").innerHTML = miniBoard(pos.s, positionNote(pos));
  try {
    const e = await post("/api/explain", { state: pos.s, agent: "dqn" });
    if (current !== "dqn") return;
    el("net-features").innerHTML = featureTable(e.features, e.feature_names);
    el("net-svg").innerHTML = networkSvg(e);
  } catch (err) { el("net-features").textContent = err.message; }
  drawTraining(info.dqn, ["random", "greedy", "minimax2"]);
}

// ------------------------------------------------------------------ value network page
function valuePage() {
  const d = info.value;
  if (!d?.available) return `<h2>Value network</h2><p class="lede">Not trained yet. Run <code>python value.py</code> (about 30 minutes).</p>`;
  const c = d.config || {}, ev = d.eval || {};
  return `
  <h2>Value network: learn to judge positions, let the rules do the rest</h2>
  <p class="lede">Instead of scoring moves, this network answers one question: <b>"how good is this position for the player to move?"</b>
  To choose a move it plays each legal move on a copy of the board, asks the network about each resulting position, and picks the
  one that is worst for the opponent. It learned by self-play, just like the DQN, but with five changes that make it far stronger.</p>
  ${tiles([[(c.games || 0).toLocaleString(), "training games"], [c.train_seconds ? Math.round(c.train_seconds / 60) + " min" : "–", "training time (CPU, numpy)"],
           [d.n_params.toLocaleString(), "learned weights"], [ev.minimax4 ? pct(ev.minimax4.win) : "–", "wins vs Minimax (4), looking only 1 move ahead"]])}
  <section>
    <h3><span class="n">1</span>What changed compared with the DQN</h3>
    <div class="tricks">
      <div><b>V(position) instead of Q(position, move)</b>Ayo has no dice, so the result of every move is known exactly. The rules engine works out where
        the seeds land; the network only has to judge the result. The DQN had to imagine the sowing inside its weights.</div>
      <div><b>Every move counts in learning</b>For each position, the target looks at <i>all</i> legal moves, not only the one that was played.</div>
      <div><b>Threats as inputs</b>12 extra inputs: how many seeds each of my pits would capture now, and each of the opponent's pits on their turn.</div>
      <div><b>Stronger teachers</b>${pct(c.teacher_frac || 0)} of games have ${(c.teachers || []).join(", ")} on one side, so it meets punishing play early.</div>
      <div><b>Leaky ReLU</b>Neurons that stop firing still pass a little signal (×${c.leak}), so they can recover. The DQN lost most of its second layer.</div>
    </div>
    <div class="formula">value of move a = r(a) − V(position after a)          (the position after my move is my opponent's to play)
target V(s)    = max over legal moves a of [ r(a) − V<sub>target</sub>(position after a) ]      (just r(a) if a ends the game)
loss           = Huber( V(s) − target )</div>
    <p class="hint" style="margin:6px 0 0">r(a) = (my captures − their captures) / 24 for that move, plus ±${c.win_bonus} if it ends the game.
    So V is roughly "the seed lead I will gain from here, divided by 24, plus 1 if I'll win".</p>
  </section>
  <section>
    <h3><span class="n">2</span>The state: what the network sees</h3>
    <p class="hint">${d.layers[0]} numbers, from the side of the player to move. The last group, "captures if played now", is new: it tells
    the network where the immediate threats are for both players.</p>
    <div class="statewrap"><div id="net-board"></div><div id="net-features"></div></div>
  </section>
  <section>
    <h3><span class="n">3</span>Inside the network: ${d.layers.join(" → ")}</h3>
    <p class="hint">The current position flowing through the network to a single number, V. Lines show the strongest contributions:
    <span style="color:var(--pos)">orange pushes up</span>, <span style="color:var(--neg)">blue pushes down</span>.</p>
    <div class="netwrap" id="net-svg"></div>${netKey()}
  </section>
  <section>
    <h3><span class="n">4</span>Live: how it chooses a move here</h3>
    <p class="hint">Each legal move is played on a copy of the board. The network judges the position the opponent then faces;
    what's bad for them is good for me.</p>
    <div id="value-moves"></div>
  </section>
  ${trainingSection(5, d, ["greedy", "minimax2", "minimax4"],
    `<div class="charts" style="grid-template-columns:1fr 2fr"><div class="chart" id="ch-v0"><h4>V of the opening position</h4><div class="sub">close to 0 = a fair game</div><div class="plot"></div></div></div>`)}
  <section>
    <h3><span class="n">6</span>Results and settings</h3>
    ${resultsTable(resultsFor(["value"]))}
    <div style="margin-top:14px">${settingsTable([
      ["Network", d.layers.join(" → ") + ` (leaky ReLU ×${c.leak}, Adam)`], ["Learning rate", c.lr], ["Batch size", c.batch],
      ["Replay buffer", `${c.buffer?.toLocaleString()} positions, each with all its next positions`],
      ["Update every", `${c.train_every} moves`], ["Target net refresh", `every ${c.target_sync?.toLocaleString()} updates`],
      ["ε schedule", `${c.eps_start} → ${c.eps_end} over first ${Math.round(c.eps_decay_frac * 100)}% of games`],
      ["Teacher games", `${pct(c.teacher_frac || 0)}: ${(c.teachers || []).join(", ")}`]])}</div>
  </section>`;
}
async function fillValue() {
  const pos = position();
  el("net-board").innerHTML = miniBoard(pos.s, positionNote(pos));
  try {
    const e = await post("/api/explain", { state: pos.s, agent: "value" });
    if (current !== "value") return;
    el("net-features").innerHTML = featureTable(e.features, e.feature_names);
    el("net-svg").innerHTML = networkSvg(e);
    el("value-moves").innerHTML = `<table class="res"><thead><tr><th>Pit</th><th class="num">Reward now (r)</th><th class="num">V for opponent after</th><th class="num">Value of move = r − V</th></tr></thead><tbody>${
      e.moves.map((m) => `<tr class="${m.pit === e.best ? "best" : ""}"><td>pit ${m.pit}${m.pit === e.best ? " ← plays this" : ""}</td><td class="num">${sign(m.reward)}</td><td class="num">${m.ends ? "game over" : sign(m.opp_value)}</td><td class="num">${sign(m.value)}</td></tr>`).join("")
    }</tbody></table>`;
  } catch (err) { el("net-features").textContent = err.message; }
  drawTraining(info.value, ["greedy", "minimax2", "minimax4"]);
}

// ------------------------------------------------------------------ deep search pages
function deepPage(withValue) {
  const name = withValue ? "search+value" : "search";
  const intro = withValue
    ? `<h2>Search + value network: look ahead, then judge with what self-play taught</h2>
       <p class="lede">This combines the two ideas. The deep search looks about 8–10 moves ahead, exactly like <b>Deep search</b>. But where the
       search has to stop, it doesn't just count captured seeds: it asks the <b>value network</b> how good the position is. This is
       the recipe behind AlphaZero (search guided by a network trained through self-play), in miniature.</p>`
    : `<h2>Deep search: check every line about 10 moves ahead</h2>
       <p class="lede">The same idea as Minimax, built for speed. It tries every sequence of moves and replies, assumes the opponent always
       plays their best, and picks the move with the best guaranteed outcome. Nothing is learned; the strength comes from looking deep.</p>`;
  return `${intro}
  <section>
    <h3><span class="n">1</span>The approach</h3>
    <div class="pipeline">
      <div><b>Deepen</b>Search 1 move ahead, then 2, 3, … until the thinking time (1 second) runs out. Always has an answer ready.</div>
      <div><b>Order</b>Try the most promising move first: the best one from the last, shallower search, then captures.</div>
      <div><b>Prune</b>Alpha-beta: skip lines the opponent would never allow. Good ordering makes this cut most of the tree.</div>
      <div><b>Remember</b>A transposition table stores positions already searched, since different move orders often reach the same board.</div>
      <div><b>Judge</b>${withValue ? "At the end of each line: <code>my lead + 24 × V(position)</code> from the value network." : "At the end of each line: <code>my captured − their captured</code>."} A finished game is ±1000.</div>
    </div>
    ${withValue ? `<p class="hint" style="margin-top:10px">Why multiply V by 24? V was trained in units of "seed lead ÷ 24", so 24 × V converts it back into seeds
      the search can add to the lead it can already see.</p>` : ""}
  </section>
  <section>
    <h3><span class="n">2</span>Live: what it thinks of your current position</h3>
    <div class="statewrap"><div id="ds-board"></div><div id="ds-live"><p class="hint">Thinking for 1 second…</p></div></div>
  </section>
  <section><h3><span class="n">3</span>Results</h3>${resultsTable(resultsFor([name]))}</section>`;
}
async function fillDeep(withValue) {
  const name = withValue ? "search+value" : "search";
  const pos = position();
  el("ds-board").innerHTML = miniBoard(pos.s, positionNote(pos));
  try {
    const r = await post("/api/explain", { state: pos.s, agent: name });
    if (current !== name) return;
    const best = Math.max(...r.moves.map((m) => m.value));
    const fmtV = (v) => (v >= 900 ? "forced win" : v <= -900 ? "forced loss" : sign(v, 1) + " seeds");
    el("ds-live").innerHTML = `${tiles([[r.depth, "moves ahead in 1 second"], [r.nodes.toLocaleString(), "positions examined"]])}
      <table class="res"><thead><tr><th>Pit</th><th class="num">Value (my lead at the end of the line)</th></tr></thead><tbody>${
        r.moves.map((m) => `<tr class="${m.value === best ? "best" : ""}"><td>pit ${m.pit}</td><td class="num">${fmtV(m.value)}</td></tr>`).join("")
      }</tbody></table><div class="line">Expected line: ${lineOfPlay(r.line, pos.s.to_move)}</div>`;
  } catch (err) { el("ds-live").textContent = err.message; }
}

// ------------------------------------------------------------------ baseline pages
function minimaxPage() {
  return `
  <h2>Minimax: look ahead, assume the opponent plays its best</h2>
  <p class="lede">Minimax doesn't learn anything. It plays out every possible sequence of moves a few turns ahead on a copy of
  the board, scores the positions at the end, and picks the move whose <i>worst case</i> is best. Deep search is the same idea, made fast.</p>
  <section>
    <h3><span class="n">1</span>The approach</h3>
    <div class="pipeline">
      <div><b>Expand</b>Try every legal move, then every reply, then every reply to that… to a fixed depth (2 or 4 moves).</div>
      <div><b>Score leaves</b>At the end of each line: <code>my captured − their captured</code>, or ±1000 if the game is won or lost.</div>
      <div><b>Back up</b>On my turn take the max, on theirs the min (the same as max of the negative: "negamax").</div>
      <div><b>Prune</b>Alpha-beta skips lines the opponent would never allow. Same answer, far fewer positions.</div>
      <div><b>Play</b>The move with the highest backed-up score (random among ties).</div>
    </div>
  </section>
  <section>
    <h3><span class="n">2</span>Live: how it scores your current position</h3>
    <div class="statewrap"><div id="mm-board"></div><div id="mm-live"><p class="hint">Searching…</p></div></div>
  </section>
  <section><h3><span class="n">3</span>Results</h3>${resultsTable(resultsFor(["minimax2", "minimax4"]))}</section>`;
}
function searchTable(r, pos) {
  const best = Math.max(...r.moves.map((m) => m.value));
  const fmtV = (v) => (v >= 900 ? "forced win" : v <= -900 ? "forced loss" : sign(v, 0) + " seeds");
  return `<h4 style="margin:0 0 4px">Looking ${r.depth} moves ahead</h4><table class="res"><thead><tr><th>Pit</th><th class="num">Captures now</th><th class="num">Value</th></tr></thead><tbody>${
    r.moves.map((m) => `<tr class="${m.value === best ? "best" : ""}"><td>pit ${m.pit}</td><td class="num">${m.captures}</td><td class="num">${fmtV(m.value)}</td></tr>`).join("")
  }</tbody></table><div class="line">Expected line: ${lineOfPlay(r.line, pos.s.to_move)}</div>`;
}
async function fillMinimax() {
  const pos = position();
  el("mm-board").innerHTML = miniBoard(pos.s, positionNote(pos));
  try {
    const [a, b] = await Promise.all([post("/api/explain", { state: pos.s, agent: "minimax2" }), post("/api/explain", { state: pos.s, agent: "minimax4" })]);
    if (current !== "minimax") return;
    el("mm-live").innerHTML = `<p class="hint">Value = (my captured − their captured) at the end of the search, counting seeds already taken,
      assuming both sides play their best within that horizon. Deeper search can change its mind.</p><div class="two"><div>${searchTable(a, pos)}</div><div>${searchTable(b, pos)}</div></div>`;
  } catch (err) { el("mm-live").textContent = err.message; }
}
function greedyPage() {
  return `
  <h2>Greedy: take the biggest capture right now</h2>
  <p class="lede">A one-line rule: try each legal move, count the seeds it captures immediately, play the biggest (random among ties).
  It never thinks about what the opponent does next, which is exactly how it loses to everything that looks ahead.</p>
  <section><h3><span class="n">1</span>The approach</h3>
    <div class="formula">move = argmax over legal pits of  (seeds captured by that move)</div></section>
  <section><h3><span class="n">2</span>Live: your current position</h3>
    <div class="statewrap"><div id="gr-board"></div><div id="gr-live"></div></div></section>
  <section><h3><span class="n">3</span>Results</h3>${resultsTable(resultsFor(["greedy"]))}</section>`;
}
async function fillGreedy() {
  const pos = position();
  el("gr-board").innerHTML = miniBoard(pos.s, positionNote(pos));
  const r = await post("/api/explain", { state: pos.s, agent: "greedy" });
  const best = Math.max(...r.moves.map((m) => m.captures));
  el("gr-live").innerHTML = `<table class="res"><thead><tr><th>Pit</th><th class="num">Captures now</th></tr></thead><tbody>${
    r.moves.map((m) => `<tr class="${m.captures === best ? "best" : ""}"><td>pit ${m.pit}</td><td class="num">${m.captures}</td></tr>`).join("")}</tbody></table>
    <p class="hint" style="margin-top:8px">${best === 0 ? "No capture is available, so Greedy picks one of these at random." : "Highlighted: the move(s) Greedy would choose."}</p>`;
}
function randomPage() {
  return `
  <h2>Random: the floor</h2>
  <p class="lede">Picks any legal move with equal probability. Every other player should beat it almost every time; if a
  "learned" agent doesn't, something is broken.</p>
  <section><h3><span class="n">1</span>Live: your current position</h3>
    <div class="statewrap"><div id="rn-board"></div><div id="rn-live"></div></div></section>
  <section><h3><span class="n">2</span>Results</h3>${resultsTable(resultsFor(["random"]))}</section>`;
}
async function fillRandom() {
  const pos = position();
  el("rn-board").innerHTML = miniBoard(pos.s, positionNote(pos));
  const r = await post("/api/explain", { state: pos.s, agent: "random" });
  el("rn-live").innerHTML = `<table class="res"><thead><tr><th>Pit</th><th class="num">Chance of being played</th></tr></thead><tbody>${
    r.moves.map((m) => `<tr><td>pit ${m.pit}</td><td class="num">${pct(m.prob)}</td></tr>`).join("")}</tbody></table>`;
}

// ------------------------------------------------------------------ references
function refsSection(name) {
  const r = (window.AYO_REFS || {})[name];
  if (!r) return "";
  return `<section class="refs">
    <h3>Academic references: ${esc(r.title)}</h3>
    <p class="hint">The published work this player is built on, and what each one contributes here.</p>
    <ol>${r.refs.map((x) => `<li><span class="cite">${x.cite}${x.url ? ` <a href="${esc(x.url)}" target="_blank" rel="noopener">link</a>` : ""}</span>
      <span class="used">${esc(x.used)}</span></li>`).join("")}</ol>
  </section>`;
}

// ------------------------------------------------------------------ navigation
const PAGES = {
  overview: [overviewPage, async () => fillOverview()],
  "search+value": [() => deepPage(true), () => fillDeep(true)],
  search: [() => deepPage(false), () => fillDeep(false)],
  value: [valuePage, fillValue],
  dqn: [dqnPage, fillDqn],
  minimax: [minimaxPage, fillMinimax],
  greedy: [greedyPage, fillGreedy],
  random: [randomPage, fillRandom],
};
function show(name) {
  current = name;
  document.querySelectorAll(".model-nav button").forEach((b) => b.classList.toggle("on", b.dataset.m === name));
  el("model-page").innerHTML = PAGES[name][0]() + refsSection(name);
  PAGES[name][1]().catch((e) => console.warn(e));
}
async function openLearn() {
  if (!info.loaded) {
    const get = (p) => fetch(p).then((r) => r.json());
    [info.dqn, info.value, info.baselines, info.tournament] = await Promise.all(
      [get("/api/model/dqn"), get("/api/model/value"), get("/api/model/baselines"), get("/api/model/tournament")]);
    info.loaded = true;
  }
  show(current);
}
el("model-nav").innerHTML = `<div class="navhead">Players</div>` + Object.entries(MODELS)
  .map(([k, m]) => `<button data-m="${k}">${m.name}<small>${m.sub}</small></button>`).join("");
el("model-nav").addEventListener("click", (ev) => { const b = ev.target.closest("button"); if (b) show(b.dataset.m); });
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach((t) => t.classList.toggle("on", t === b));
  el("tab-play").hidden = b.dataset.tab !== "play";
  el("tab-learn").hidden = b.dataset.tab !== "learn";
  if (b.dataset.tab === "learn") openLearn();
}));
let rt;
window.addEventListener("resize", () => {
  clearTimeout(rt);
  rt = setTimeout(() => {
    if (el("tab-learn").hidden) return;
    if (current === "dqn") drawTraining(info.dqn, ["random", "greedy", "minimax2"]);
    if (current === "value") drawTraining(info.value, ["greedy", "minimax2", "minimax4"]);
    if (current === "overview") fillOverview();
  }, 150);
});
})();
