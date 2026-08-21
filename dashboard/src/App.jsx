import React, { useEffect, useState } from "react";
import { api } from "./api.js";
import Overview from "./components/Overview.jsx";
import AlertQueue from "./components/AlertQueue.jsx";
import Rings from "./components/Rings.jsx";

const TABS = ["overview", "alerts", "rings"];

export default function App() {
  const [tab, setTab] = useState("overview");
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    api.overview().then(setData).catch((e) => setErr(String(e)));
  }, []);

  return (
    <div className="app">
      <header>
        <h1>MuleNet</h1>
        <span className="sub">
          federated mule detection
          {data && ` · ${data.meta.banks.join(" · ")} · run ${data.meta.generated_at}`}
        </span>
        <nav>
          {TABS.map((t) => (
            <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>
              {t}
            </button>
          ))}
        </nav>
      </header>

      <main>
        {err && (
          <div className="card err">
            {err}
            <div className="muted" style={{ marginTop: 8 }}>
              Start the API with <code>uvicorn api.main:app --port 8000</code> after
              running <code>scripts/run_pipeline.py</code>.
            </div>
          </div>
        )}
        {!data && !err && <div className="muted">loading…</div>}
        {data && tab === "overview" && <Overview data={data} />}
        {data && tab === "alerts" && <AlertQueue banks={data.banks} />}
        {data && tab === "rings" && <Rings />}
      </main>
    </div>
  );
}
