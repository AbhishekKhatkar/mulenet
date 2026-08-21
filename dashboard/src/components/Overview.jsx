import React from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

const AXIS = { stroke: "#8b98a8", fontSize: 11 };
const TIP = {
  contentStyle: { background: "#1e242c", border: "1px solid #2a323c", borderRadius: 6, fontSize: 12 },
  labelStyle: { color: "#8b98a8" },
};

function Stat({ value, label }) {
  return (
    <div className="card stat">
      <div className="v">{value}</div>
      <div className="l">{label}</div>
    </div>
  );
}

const fmt = (n) => (n == null ? "-" : n.toLocaleString());

export default function Overview({ data }) {
  const { meta, results, cleaning, federated, counts } = data;

  const headline = results.filter((r) =>
    ["siloed (no sharing)", "MuleNet (federated)", "typology rule only", "centralised (pooled)"].includes(r.model)
  );
  const sil = results.find((r) => r.model === "siloed (no sharing)");
  const fed = results.find((r) => r.model === "MuleNet (federated)");
  const lift = sil && fed ? fed.pr_auc - sil.pr_auc : 0;

  const cleanChart = cleaning.filter((c) => c.removed > 0).map((c) => ({ ...c }));

  return (
    <div className="grid" style={{ gap: 14 }}>
      <div className="grid c4">
        <Stat value={fmt(counts.accounts)} label="accounts monitored" />
        <Stat value={fmt(counts.transactions)} label="transactions after cleaning" />
        <Stat value={fmt(counts.alerts)} label={`alerts (${(meta.alert_budget * 100).toFixed(0)}% budget)`} />
        <Stat value={fmt(counts.rings)} label="rings assembled" />
      </div>

      <div className="grid c2">
        <div className="card">
          <h3>Detection quality</h3>
          <ResponsiveContainer width="100%" height={230}>
            <BarChart data={headline} layout="vertical" margin={{ left: 60, right: 20 }}>
              <CartesianGrid stroke="#242b34" horizontal={false} />
              <XAxis type="number" domain={[0, 1]} {...AXIS} />
              <YAxis type="category" dataKey="model" width={130} {...AXIS} />
              <Tooltip {...TIP} formatter={(v) => v.toFixed(4)} />
              <Bar dataKey="pr_auc" name="PR-AUC" radius={[0, 3, 3, 0]}>
                {headline.map((r, i) => (
                  <Cell key={i} fill={r.model.startsWith("MuleNet") ? "#5aa9e6" : "#3d4854"} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div className="muted" style={{ fontSize: 12 }}>
            Federation lifts PR-AUC by {lift >= 0 ? "+" : ""}{lift.toFixed(4)} over the
            siloed status quo. Both rows score the same per-bank views — only the
            training differs.
          </div>
        </div>

        <div className="card">
          <h3>Federated training · {meta.records_exchanged} customer records shared</h3>
          <ResponsiveContainer width="100%" height={230}>
            <LineChart data={federated} margin={{ left: 0, right: 12 }}>
              <CartesianGrid stroke="#242b34" />
              <XAxis dataKey="round" {...AXIS} />
              <YAxis {...AXIS} />
              <Tooltip {...TIP} />
              <Line
                type="monotone" dataKey="mean_client_loss" name="mean client loss"
                stroke="#5aa9e6" dot={false} strokeWidth={2}
              />
            </LineChart>
          </ResponsiveContainer>
          <div className="kv">
            <span className="k">rounds</span><span className="v">{federated.length}</span>
            <span className="k">weights exchanged per round</span>
            <span className="v">{fmt(federated[0]?.weights_exchanged)} floats</span>
            <span className="k">DP noise std</span><span className="v">{meta.dp_noise_std}</span>
          </div>
        </div>
      </div>

      <div className="grid c2">
        <div className="card">
          <h3>Rows removed during cleaning</h3>
          <ResponsiveContainer width="100%" height={210}>
            <BarChart data={cleanChart} margin={{ left: 0, right: 12, bottom: 40 }}>
              <CartesianGrid stroke="#242b34" vertical={false} />
              <XAxis dataKey="step" angle={-35} textAnchor="end" interval={0} height={70} {...AXIS} />
              <YAxis {...AXIS} />
              <Tooltip {...TIP} />
              <Bar dataKey="removed" fill="#4fa87a" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <div className="muted" style={{ fontSize: 12 }}>
            {fmt(meta.cleaning.rows_in)} raw → {fmt(meta.cleaning.rows_out)} usable.
          </div>
        </div>

        <div className="card">
          <h3>Full results</h3>
          <table>
            <thead>
              <tr>
                <th>model</th>
                <th className="num">PR-AUC</th>
                <th className="num">R@1%FPR</th>
                <th className="num">P@5%</th>
                <th className="num">F1</th>
              </tr>
            </thead>
            <tbody>
              {results.map((r) => (
                <tr key={r.model} style={{ cursor: "default" }}>
                  <td className={r.model.startsWith("MuleNet") ? "" : "muted"}>{r.model}</td>
                  <td className="num">{r.pr_auc?.toFixed(4)}</td>
                  <td className="num">{r["recall@1%fpr"]?.toFixed(4)}</td>
                  <td className="num">{r["precision@5%"]?.toFixed(4)}</td>
                  <td className="num">{r.best_f1?.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <h3>Ring level</h3>
        <div className="grid c4">
          <div><div className="stat"><div className="v">{(meta.ring_recall.ring_recall * 100).toFixed(0)}%</div><div className="l">planted rings surfaced</div></div></div>
          <div><div className="stat"><div className="v">{meta.ring_recall.rings_hit}/{meta.ring_recall.rings}</div><div className="l">rings hit</div></div></div>
          <div><div className="stat"><div className="v">{(meta.ring_recall.mean_ring_coverage * 100).toFixed(0)}%</div><div className="l">mean members caught per ring</div></div></div>
          <div><div className="stat"><div className="v">{meta.seeds.n_seed_positive}</div><div className="l">typology seeds used (no labels)</div></div></div>
        </div>
      </div>
    </div>
  );
}
