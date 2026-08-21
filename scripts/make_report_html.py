"""
One self-contained HTML file with the whole run in it.

    python scripts/make_report_html.py

Writes artifacts/mulenet_report.html. Everything -- results, the cleaning
audit, the ring networks, the case notes -- is embedded as JSON in the page, so
it opens from disk with no server, no API and no build step. That is what makes
it usable inside a Colab cell, and it is also the thing to email to someone who
just wants to look at the output.

Cytoscape is inlined from dashboard/node_modules if it is there, so the file
works with no network at all. If it is not (npm install never ran) the page
falls back to the CDN, and if that is unreachable too the graph panel says so
and the rest of the report still works.
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mulenet import config, graph, preprocess, rings  # noqa: E402

MAX_ALERTS = 300
MAX_RING_NETS = 20
NET_CAP = 70


def collect(root, cfg):
    art = root / cfg.paths["artifacts"]
    proc = root / cfg.paths["processed"]
    raw = root / cfg.paths["raw"]

    meta = json.loads((art / "meta.json").read_text())
    results = pd.read_csv(art / "results.csv")
    cleaning = pd.read_csv(art / "cleaning_report.csv")
    scores = pd.read_csv(art / "scores.csv").set_index("account_id")
    alerts = pd.read_csv(art / "alerts.csv").set_index("account_id")
    ring_summary = pd.read_csv(art / "rings.csv")
    transcript = pd.read_csv(art / "federated_transcript.csv")
    cases = json.loads((art / "cases.json").read_text())

    acc = pd.read_csv(raw / "accounts.csv")
    feats = pd.read_parquet(proc / "features.parquet")
    tx = pd.read_parquet(proc / "transactions_clean.parquet")

    y = acc.set_index("account_id").is_mule.reindex(feats.index).fillna(0).values.astype(int)
    tr, _, _ = preprocess.split(feats.index, y, cfg)
    fs = preprocess.FeatureSpace(cfg).fit(feats.iloc[tr])
    g = graph.build(tx, feats, acc, fs)

    risk = scores.risk.to_dict()
    cluster = scores.cluster.to_dict() if "cluster" in scores else {}

    nets = {}
    for c in ring_summary.cluster.head(MAX_RING_NETS):
        members = scores.index[scores.get("cluster").eq(c)] if "cluster" in scores else []
        if len(members) == 0:
            continue
        anchor = scores.loc[members].risk.idxmax()
        net = rings.ego_network(g, anchor, hops=2, cap=NET_CAP)
        for n in net["nodes"]:
            n["risk"] = float(risk.get(n["id"], 0.0))
            cl = cluster.get(n["id"])
            n["cluster"] = None if cl is None or pd.isna(cl) else int(cl)
            n["focus"] = n["id"] == anchor
        net["anchor"] = anchor
        nets[int(c)] = net

    return {
        "meta": meta,
        "results": results.round(4).to_dict(orient="records"),
        "cleaning": cleaning.fillna("").to_dict(orient="records"),
        "transcript": transcript.to_dict(orient="records"),
        "rings": ring_summary.round(4).to_dict(orient="records"),
        "nets": nets,
        "alerts": alerts.head(MAX_ALERTS).round(4).reset_index().fillna("").to_dict(orient="records"),
        "cases": {k: v["note"] for k, v in cases.items()},
    }


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MuleNet report</title>
__CYTOSCAPE__
<style>
:root{--bg:#0f1216;--panel:#171b21;--panel2:#1e242c;--line:#2a323c;--text:#dfe5ec;
--muted:#8b98a8;--accent:#5aa9e6;--crit:#e5534b;--high:#e08c3a;--med:#d4b13c;--ok:#4fa87a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
font:14px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.mono{font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace}
header{padding:16px 22px;border-bottom:1px solid var(--line);background:var(--panel);
display:flex;align-items:baseline;gap:14px;flex-wrap:wrap}
header h1{margin:0;font-size:17px;letter-spacing:.4px}
header .sub{color:var(--muted);font-size:12px}
nav{margin-left:auto;display:flex;gap:4px}
nav button{background:transparent;border:1px solid transparent;color:var(--muted);
padding:6px 13px;border-radius:6px;cursor:pointer;font-size:13px}
nav button:hover{color:var(--text)}
nav button.on{background:var(--panel2);color:var(--text);border-color:var(--line)}
main{padding:18px 22px;max-width:1500px;margin:0 auto}
.grid{display:grid;gap:14px}.c2{grid-template-columns:1fr 1fr}
.c4{grid-template-columns:repeat(4,1fr)}
.split{display:grid;grid-template-columns:340px 1fr;gap:14px;align-items:start}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.card h3{margin:0 0 10px;font-size:11.5px;text-transform:uppercase;letter-spacing:.7px;
color:var(--muted);font-weight:600}
.v{font-size:26px;font-weight:600;letter-spacing:-.5px}.l{color:var(--muted);font-size:12px}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;color:var(--muted);font-weight:500;font-size:11px;text-transform:uppercase;
letter-spacing:.5px;padding:6px 8px;border-bottom:1px solid var(--line)}
td{padding:6px 8px;border-bottom:1px solid #20262e}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tbody tr.pick{cursor:pointer}tbody tr.pick:hover{background:var(--panel2)}
tbody tr.sel{background:#223043}
tr.hl td{color:var(--accent);font-weight:600}
.badge{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;font-weight:600}
.b-CRITICAL{background:#3a1f1e;color:var(--crit)}.b-HIGH{background:#3a2b1a;color:var(--high)}
.b-MEDIUM{background:#383219;color:var(--med)}.b-LOW{background:#1d2c25;color:var(--ok)}
.bar{height:16px;background:#232a33;border-radius:3px;overflow:hidden;position:relative}
.bar>span{display:block;height:100%;background:var(--accent)}
.bar.grey>span{background:#3d4854}
pre.note{background:#0c0f13;border:1px solid var(--line);border-radius:6px;padding:14px;
font-size:12px;line-height:1.55;overflow:auto;white-space:pre-wrap;color:#c8d2de;max-height:560px}
.cy{height:470px;background:#0c0f13;border:1px solid var(--line);border-radius:6px}
.legend{display:flex;gap:14px;font-size:11.5px;color:var(--muted);margin-top:8px;flex-wrap:wrap}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
.muted{color:var(--muted)}.hide{display:none}
.note-small{color:var(--muted);font-size:12px;margin-top:8px}
.spark{display:flex;align-items:flex-end;gap:2px;height:120px}
.spark i{flex:1;background:var(--accent);border-radius:1px 1px 0 0;min-height:1px}
</style>
</head>
<body>
<header>
  <h1>MuleNet</h1>
  <span class="sub" id="sub"></span>
  <nav>
    <button data-tab="overview" class="on">overview</button>
    <button data-tab="alerts">alerts</button>
    <button data-tab="rings">rings</button>
  </nav>
</header>
<main>
  <section id="overview"></section>
  <section id="alerts" class="hide"></section>
  <section id="rings" class="hide"></section>
</main>
<script id="payload" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById("payload").textContent);
const n = x => (x==null||x==="")?"-":Number(x).toLocaleString();
const f4 = x => (x==null||x==="")?"-":Number(x).toFixed(4);
const band = r => r>=0.99?"CRITICAL":r>=0.97?"HIGH":r>=0.93?"MEDIUM":"LOW";
const HEAD = ["typology rule only","siloed (no sharing)","MuleNet (federated)","centralised (pooled)"];

document.getElementById("sub").textContent =
  `federated mule detection · ${D.meta.banks.join(" · ")} · run ${D.meta.generated_at}`;

document.querySelectorAll("nav button").forEach(b => b.onclick = () => {
  document.querySelectorAll("nav button").forEach(x => x.classList.remove("on"));
  b.classList.add("on");
  ["overview","alerts","rings"].forEach(t =>
    document.getElementById(t).classList.toggle("hide", t !== b.dataset.tab));
  if (b.dataset.tab === "rings") drawRing(currentRing);
});

/* ---------- overview ---------- */
function stat(v,l){return `<div class="card"><div class="v">${v}</div><div class="l">${l}</div></div>`}
function overview(){
  const m = D.meta, R = D.results;
  const head = HEAD.map(k => R.find(r => r.model === k)).filter(Boolean);
  const max = Math.max(...head.map(r => r.pr_auc));
  const clean = D.cleaning.filter(c => c.removed > 0);
  const cmax = Math.max(...clean.map(c => c.removed), 1);
  const loss = D.transcript.map(t => t.mean_client_loss);
  const lmax = Math.max(...loss);

  document.getElementById("overview").innerHTML = `
  <div class="grid" style="gap:14px">
    <div class="grid c4">
      ${stat(n(m.n_accounts),"accounts monitored")}
      ${stat(n(m.n_transactions),"transactions after cleaning")}
      ${stat(n(D.alerts.length ? Math.round(m.n_accounts*m.alert_budget) : 0),
             `alerts (${(m.alert_budget*100).toFixed(0)}% budget)`)}
      ${stat(n(D.rings.length),"rings assembled")}
    </div>

    <div class="grid c2">
      <div class="card"><h3>Detection quality — PR-AUC</h3>
        ${head.map(r => `
          <div style="margin-bottom:10px">
            <div style="display:flex;justify-content:space-between;font-size:12.5px">
              <span${r.model.startsWith("MuleNet")?' style="color:var(--accent);font-weight:600"':' class="muted"'}>${r.model}</span>
              <span class="mono">${f4(r.pr_auc)}</span></div>
            <div class="bar${r.model.startsWith("MuleNet")?"":" grey"}">
              <span style="width:${(r.pr_auc/max*100).toFixed(1)}%"></span></div>
          </div>`).join("")}
        <div class="note-small">Both middle rows score the same per-bank views.
          Only the training differs.</div>
      </div>

      <div class="card"><h3>Federated training · ${m.records_exchanged} customer records shared</h3>
        <div class="spark">
          ${loss.map(v=>`<i style="height:${(v/lmax*100).toFixed(1)}%" title="${v.toFixed(4)}"></i>`).join("")}
        </div>
        <div class="note-small">mean client loss over ${D.transcript.length} rounds ·
          ${n(D.transcript[0]?.weights_exchanged)} floats exchanged per round ·
          DP noise std ${m.dp_noise_std}</div>
      </div>
    </div>

    <div class="grid c2">
      <div class="card"><h3>Cleaning audit</h3>
        <table><thead><tr><th>step</th><th class="num">removed</th><th>note</th></tr></thead><tbody>
        ${D.cleaning.map(c=>`<tr><td class="${c.removed>0?"":"muted"}">${c.step}</td>
          <td class="num">${n(c.removed)}</td><td class="muted" style="font-size:11.5px">${c.note||""}</td></tr>`).join("")}
        </tbody></table>
        <div class="note-small">${n(m.cleaning.rows_in)} raw → ${n(m.cleaning.rows_out)} usable</div>
      </div>

      <div class="card"><h3>Full results</h3>
        <table><thead><tr><th>model</th><th class="num">PR-AUC</th>
        <th class="num">R@1%FPR</th><th class="num">P@5%</th><th class="num">F1</th></tr></thead><tbody>
        ${D.results.map(r=>`<tr class="${r.model.startsWith("MuleNet")?"hl":""}">
          <td class="${r.model.startsWith("MuleNet")?"":"muted"}">${r.model}</td>
          <td class="num">${f4(r.pr_auc)}</td><td class="num">${f4(r["recall@1%fpr"])}</td>
          <td class="num">${f4(r["precision@5%"])}</td><td class="num">${f4(r.best_f1)}</td></tr>`).join("")}
        </tbody></table>
      </div>
    </div>

    <div class="card"><h3>Ring level</h3>
      <div class="grid c4">
        ${stat((m.ring_recall.ring_recall*100).toFixed(0)+"%","planted rings surfaced")}
        ${stat(m.ring_recall.rings_hit+"/"+m.ring_recall.rings,"rings hit")}
        ${stat((m.ring_recall.mean_ring_coverage*100).toFixed(0)+"%","mean members caught per ring")}
        ${stat(m.seeds.n_seed_positive,"typology seeds (no labels used)")}
      </div>
    </div>
  </div>`;
}

/* ---------- alerts ---------- */
let currentAlert = null;
function alertsTab(){
  document.getElementById("alerts").innerHTML = `
  <div class="split">
    <div class="card" style="padding:0;overflow:hidden">
      <div style="padding:11px 14px;border-bottom:1px solid var(--line)" class="muted">
        top ${D.alerts.length} of the alert queue</div>
      <div style="max-height:74vh;overflow:auto">
        <table><thead><tr><th>#</th><th>account</th><th>bank</th><th class="num">risk</th></tr></thead>
        <tbody id="alertRows"></tbody></table>
      </div>
    </div>
    <div id="alertDetail"></div>
  </div>`;

  document.getElementById("alertRows").innerHTML = D.alerts.map(a=>`
    <tr class="pick" data-id="${a.account_id}">
      <td class="muted">${a.rank}</td><td class="mono" style="font-size:12px">${a.account_id}</td>
      <td class="muted">${a.bank}</td>
      <td class="num"><span class="badge b-${band(a.risk)}">${Number(a.risk).toFixed(3)}</span></td>
    </tr>`).join("");

  document.querySelectorAll("#alertRows tr").forEach(tr =>
    tr.onclick = () => showAlert(tr.dataset.id));
  showAlert(D.alerts[0]?.account_id);
}
function showAlert(id){
  if(!id) return;
  currentAlert = id;
  document.querySelectorAll("#alertRows tr").forEach(tr =>
    tr.classList.toggle("sel", tr.dataset.id === id));
  const a = D.alerts.find(x => x.account_id === id) || {};
  const note = D.cases[id];
  document.getElementById("alertDetail").innerHTML = `
    <div class="card" style="margin-bottom:14px">
      <div style="display:flex;align-items:center;gap:12px">
        <div><div class="mono" style="font-size:16px">${id}</div>
          <div class="muted" style="font-size:12px">${a.bank||""} ·
            cluster ${a.cluster===""||a.cluster==null?"—":a.cluster}</div></div>
        <span class="badge b-${band(a.risk)}" style="font-size:13px;padding:3px 10px">
          ${band(a.risk)} ${Number(a.risk).toFixed(3)}</span>
      </div>
    </div>
    <div class="card">${note ? `<pre class="note">${note.replace(/</g,"&lt;")}</pre>`
      : `<div class="muted">No case note was pre-rendered for this account.
         run_pipeline.py renders the top N; raise --n-cases to cover more.</div>`}</div>`;
}

/* ---------- rings ---------- */
let currentRing = null, cy = null;
function ringsTab(){
  document.getElementById("rings").innerHTML = `
  <div class="split">
    <div class="card" style="padding:0;overflow:hidden">
      <div style="padding:11px 14px;border-bottom:1px solid var(--line)" class="muted">
        ${D.rings.length} rings assembled from the alert queue</div>
      <div style="max-height:74vh;overflow:auto">
        <table><thead><tr><th>#</th><th class="num">size</th><th>banks</th><th class="num">risk</th></tr></thead>
        <tbody id="ringRows"></tbody></table>
      </div>
    </div>
    <div><div id="ringHead"></div>
      <div class="card"><h3>Ring network</h3><div id="cy" class="cy"></div>
      <div class="legend">
        <span><i style="background:#5aa9e6"></i>anchor</span>
        <span><i style="background:#e5534b"></i>critical</span>
        <span><i style="background:#e08c3a"></i>high</span>
        <span><i style="background:#d4b13c"></i>medium</span>
        <span><i style="background:#4a5563"></i>not flagged</span>
        <span class="muted">node size = risk · edge width = value moved</span>
      </div></div></div>
  </div>`;

  document.getElementById("ringRows").innerHTML = D.rings.map(r=>`
    <tr class="pick" data-c="${r.cluster}">
      <td>${r.cluster}</td><td class="num">${r.size}</td>
      <td class="muted" style="font-size:11.5px">${r.banks}</td>
      <td class="num">${Number(r.mean_risk).toFixed(3)}</td></tr>`).join("");
  document.querySelectorAll("#ringRows tr").forEach(tr =>
    tr.onclick = () => drawRing(Number(tr.dataset.c)));

  const first = D.rings.find(r => D.nets[r.cluster]);
  drawRing(first ? first.cluster : null);
}
function colour(risk, focus){
  if(focus) return "#5aa9e6";
  if(risk>=0.99) return "#e5534b";
  if(risk>=0.97) return "#e08c3a";
  if(risk>=0.93) return "#d4b13c";
  return "#4a5563";
}
function drawRing(c){
  if(c==null) return;
  currentRing = c;
  document.querySelectorAll("#ringRows tr").forEach(tr =>
    tr.classList.toggle("sel", Number(tr.dataset.c) === c));
  const r = D.rings.find(x => x.cluster === c) || {};
  document.getElementById("ringHead").innerHTML = `
    <div class="card" style="margin-bottom:14px"><h3>Cluster ${c}</h3>
      <div class="grid c4">
        <div><div class="v">${r.size}</div><div class="l">accounts</div></div>
        <div><div class="v">${r.n_banks}</div><div class="l">banks spanned</div></div>
        <div><div class="v">${r.internal_edges}</div><div class="l">internal transfers</div></div>
        <div><div class="v">${Number(r.mean_risk).toFixed(3)}</div><div class="l">mean risk</div></div>
      </div>
      <div class="note-small">${r.n_banks>1
        ? "This ring crosses bank boundaries. No single member bank could see it end to end."
        : "Contained within one bank."}</div></div>`;

  const net = D.nets[c];
  const box = document.getElementById("cy");
  if(!net || typeof cytoscape === "undefined"){
    box.innerHTML = `<div class="muted" style="padding:16px">
      ${!net ? "No network was exported for this cluster."
             : "Cytoscape could not load (offline?). The tables above still work."}</div>`;
    return;
  }
  box.innerHTML = "";
  if(cy) cy.destroy();
  cy = cytoscape({
    container: box,
    elements: [
      ...net.nodes.map(nd => ({data:{id:nd.id, label:nd.id.slice(0,4)+"…"+nd.id.slice(-4),
        colour:colour(nd.risk, nd.focus), size: nd.focus?34:16+nd.risk*16}})),
      ...net.edges.map((e,i) => ({data:{id:"e"+i, source:e.source, target:e.target,
        width: Math.max(1, Math.log10(e.value+10)-0.6)}}))
    ],
    style: [
      {selector:"node", style:{"background-color":"data(colour)","width":"data(size)",
        "height":"data(size)","label":"data(label)","font-size":8,"color":"#8b98a8",
        "text-valign":"bottom","text-margin-y":3}},
      {selector:"edge", style:{"width":"data(width)","line-color":"#39434f",
        "target-arrow-color":"#39434f","target-arrow-shape":"triangle","arrow-scale":0.6,
        "curve-style":"bezier","opacity":0.75}}
    ],
    layout:{name:"cose", animate:false, nodeRepulsion:9000, idealEdgeLength:70}
  });
}

overview(); alertsTab(); ringsTab();
</script>
</body>
</html>
"""


CDN = ('<script src="https://cdnjs.cloudflare.com/ajax/libs/'
       'cytoscape/3.30.2/cytoscape.min.js"></script>')


def cytoscape_tag(root):
    """prefer the copy npm already pulled down, so the report needs no network"""
    local = root / "dashboard" / "node_modules" / "cytoscape" / "dist" / "cytoscape.min.js"
    if local.is_file():
        js = local.read_text(encoding="utf-8").replace("</script>", "<\\/script>")
        return f"<script>{js}</script>", "inlined"
    return CDN, "cdn"


def main():
    cfg = config.load()
    root = Path(__file__).resolve().parents[1]
    art = config.resolve(cfg, "artifacts")

    data = collect(root, cfg)
    # </script> inside the payload would close the tag early
    payload = json.dumps(data, default=float).replace("</", "<\\/")
    tag, how = cytoscape_tag(root)
    html = TEMPLATE.replace("__CYTOSCAPE__", tag).replace("__DATA__", payload)

    out = art / "mulenet_report.html"
    out.write_text(html, encoding="utf-8")
    print(f"{out}  ({out.stat().st_size / 1024:.0f} KB, cytoscape {how})")
    print(f"  {len(data['alerts'])} alerts, {len(data['rings'])} rings, "
          f"{len(data['nets'])} networks, {len(data['cases'])} case notes embedded")


if __name__ == "__main__":
    main()
