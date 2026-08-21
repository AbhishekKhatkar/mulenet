import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import NetworkGraph from "./NetworkGraph.jsx";

function band(r) {
  if (r >= 0.99) return "CRITICAL";
  if (r >= 0.97) return "HIGH";
  if (r >= 0.93) return "MEDIUM";
  return "LOW";
}

const money = (n) => "₹" + Math.round(n).toLocaleString("en-IN");
const when = (ts) => new Date(ts * 1000).toISOString().slice(0, 16).replace("T", " ");

export default function AlertQueue({ banks }) {
  const [rows, setRows] = useState([]);
  const [total, setTotal] = useState(0);
  const [bank, setBank] = useState("");
  const [sel, setSel] = useState(null);
  const [detail, setDetail] = useState(null);
  const [net, setNet] = useState(null);
  const [tab, setTab] = useState("note");

  useEffect(() => {
    api.alerts({ bank, limit: 150 }).then((d) => {
      setRows(d.items);
      setTotal(d.total);
      if (d.items.length) setSel(d.items[0].account_id);
    });
  }, [bank]);

  useEffect(() => {
    if (!sel) return;
    setDetail(null);
    setNet(null);
    api.account(sel).then(setDetail);
    api.network(sel, 2).then(setNet);
  }, [sel]);

  return (
    <div className="split">
      <div className="card" style={{ padding: 0, overflow: "hidden" }}>
        <div style={{ padding: "12px 14px", borderBottom: "1px solid var(--line)" }}>
          <div className="toolbar" style={{ marginBottom: 0 }}>
            <select value={bank} onChange={(e) => setBank(e.target.value)}>
              <option value="">all banks</option>
              {banks.map((b) => <option key={b} value={b}>{b}</option>)}
            </select>
            <span className="muted">{total} in queue</span>
          </div>
        </div>
        <div style={{ maxHeight: "calc(100vh - 190px)", overflow: "auto" }}>
          <table>
            <thead>
              <tr>
                <th>#</th><th>account</th><th>bank</th><th className="num">risk</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr
                  key={r.account_id}
                  className={r.account_id === sel ? "sel" : ""}
                  onClick={() => setSel(r.account_id)}
                >
                  <td className="muted">{r.rank}</td>
                  <td className="mono" style={{ fontSize: 12 }}>{r.account_id}</td>
                  <td className="muted">{r.bank}</td>
                  <td className="num">
                    <span className={`badge b-${band(r.risk)}`}>{r.risk.toFixed(3)}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div>
        {!detail && <div className="card muted">Select an account.</div>}
        {detail && (
          <>
            <div className="card" style={{ marginBottom: 14 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                <div>
                  <div className="mono" style={{ fontSize: 16 }}>{detail.account_id}</div>
                  <div className="muted" style={{ fontSize: 12 }}>
                    {detail.score.bank} · cluster{" "}
                    {detail.score.cluster == null ? "—" : detail.score.cluster}
                  </div>
                </div>
                <span className={`badge b-${band(detail.score.risk)}`} style={{ fontSize: 13, padding: "3px 10px" }}>
                  {band(detail.score.risk)} {detail.score.risk.toFixed(3)}
                </span>
                <div style={{ marginLeft: "auto" }} className="toolbar">
                  {["note", "network", "transactions", "features"].map((t) => (
                    <button
                      key={t}
                      className="act"
                      style={{
                        background: tab === t ? "var(--accent)" : "var(--panel-2)",
                        color: tab === t ? "#06121c" : "var(--muted)",
                      }}
                      onClick={() => setTab(t)}
                    >
                      {t}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {tab === "note" && (
              <div className="card">
                {detail.case ? (
                  <pre className="note">{detail.case.note}</pre>
                ) : (
                  <div className="muted">
                    No case note pre-rendered for this account. run_pipeline.py renders
                    the top N by default; raise --n-cases to cover more of the queue.
                  </div>
                )}
              </div>
            )}

            {tab === "network" && (
              <div className="card">
                <h3>Money flow, 2 hops</h3>
                {net ? <NetworkGraph data={net} onPick={setSel} /> : <div className="muted">loading…</div>}
              </div>
            )}

            {tab === "transactions" && (
              <div className="card">
                <h3>Last 50 transactions</h3>
                <div style={{ maxHeight: 460, overflow: "auto" }}>
                  <table>
                    <thead>
                      <tr>
                        <th>when</th><th>dir</th><th>counterparty</th>
                        <th>channel</th><th className="num">amount</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.recent_transactions.map((t) => (
                        <tr key={t.txn_id} style={{ cursor: "default" }}>
                          <td className="muted mono" style={{ fontSize: 11.5 }}>{when(t.ts)}</td>
                          <td style={{ color: t.direction === "in" ? "var(--ok)" : "var(--high)" }}>
                            {t.direction}
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {t.direction === "in" ? t.src_account : t.dst_account}
                          </td>
                          <td className="muted">{t.channel}</td>
                          <td className="num">{money(t.amount_inr)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {tab === "features" && (
              <div className="card">
                <h3>Feature vector</h3>
                <div className="grid c3">
                  {Object.entries(detail.features)
                    .filter(([, v]) => typeof v === "number")
                    .map(([k, v]) => (
                      <div className="kv" key={k}>
                        <span className="k">{k}</span>
                        <span className="v">
                          {Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : v.toFixed(3)}
                        </span>
                      </div>
                    ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
