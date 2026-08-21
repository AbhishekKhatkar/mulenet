import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import NetworkGraph from "./NetworkGraph.jsx";

export default function Rings() {
  const [rings, setRings] = useState([]);
  const [sel, setSel] = useState(null);
  const [detail, setDetail] = useState(null);
  const [net, setNet] = useState(null);

  useEffect(() => {
    api.rings().then((r) => {
      setRings(r);
      if (r.length) setSel(r[0].cluster);
    });
  }, []);

  useEffect(() => {
    if (sel == null) return;
    setNet(null);
    api.ring(sel).then((d) => {
      setDetail(d);
      // draw the network around the highest risk member of the ring
      const top = [...(d.members || [])].sort((a, b) => b.risk - a.risk)[0];
      if (top) api.network(top.account_id, 2).then(setNet);
    });
  }, [sel]);

  return (
    <div className="split">
      <div className="card" style={{ padding: 0, overflow: "hidden" }}>
        <div style={{ padding: "12px 14px", borderBottom: "1px solid var(--line)" }}>
          <span className="muted">{rings.length} rings assembled from the alert queue</span>
        </div>
        <div style={{ maxHeight: "calc(100vh - 190px)", overflow: "auto" }}>
          <table>
            <thead>
              <tr>
                <th>#</th><th className="num">size</th><th>banks</th><th className="num">risk</th>
              </tr>
            </thead>
            <tbody>
              {rings.map((r) => (
                <tr key={r.cluster} className={r.cluster === sel ? "sel" : ""} onClick={() => setSel(r.cluster)}>
                  <td>{r.cluster}</td>
                  <td className="num">{r.size}</td>
                  <td className="muted" style={{ fontSize: 11.5 }}>{r.banks}</td>
                  <td className="num">{r.mean_risk.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div>
        {detail?.summary && (
          <div className="card" style={{ marginBottom: 14 }}>
            <h3>Cluster {detail.summary.cluster}</h3>
            <div className="grid c4">
              <div className="stat"><div className="v">{detail.summary.size}</div><div className="l">accounts</div></div>
              <div className="stat"><div className="v">{detail.summary.n_banks}</div><div className="l">banks spanned</div></div>
              <div className="stat"><div className="v">{detail.summary.internal_edges}</div><div className="l">internal transfers</div></div>
              <div className="stat"><div className="v">{detail.summary.mean_risk.toFixed(3)}</div><div className="l">mean risk</div></div>
            </div>
            <div className="muted" style={{ fontSize: 12, marginTop: 8 }}>
              {detail.summary.n_banks > 1
                ? "This ring crosses bank boundaries. No single member bank could see it end to end."
                : "Contained within one bank."}
            </div>
          </div>
        )}

        <div className="card">
          <h3>Ring network</h3>
          {net ? <NetworkGraph data={net} /> : <div className="muted">loading…</div>}
        </div>
      </div>
    </div>
  );
}
