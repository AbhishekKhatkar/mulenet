> **Note.** This is the original planning document, kept for the project
> report's methodology chapter. The implementation diverged from it in two
> places worth writing up: the label-free layer became weak supervision +
> PU learning rather than a pure graph autoencoder (reconstruction error on
> its own scored barely above the base rate), and the pooled-data baseline
> turned out not to be an upper bound. See `README.md` for what was actually
> built and measured.

---

# MuleNet — Privacy-Preserving Federated Graph Intelligence for Mule Account Detection

**Final Year Project Blueprint**
Prepared for: Bhuvan Patyal | Domain: Banking / FinTech · AI-ML · Full-Stack

---

## 1. One-Line Pitch

> *Banks can't catch mule accounts because each bank only sees its own slice of the money trail — and privacy law forbids them from pooling data. MuleNet lets multiple banks train one shared detection model **without ever exchanging customer data**, using a temporal graph neural network that needs no fraud labels, and outputs a ready-to-action investigation report instead of yet another alert.*

---

## 2. Problem Statement

### 2.1 What is a mule account?

A **money mule account** is a real bank account, opened with valid KYC by a real person, that is rented or sold to fraudsters. When a victim is defrauded, the stolen money is routed through a chain of 4–8 mule accounts within minutes and cashed out — making the trail untraceable.

### 2.2 Scale of the problem (India, 2026)

| Metric | Value |
|---|---|
| Suspected mule accounts / VPAs flagged | **5,24,121 in March 2026 alone** |
| Share that were misused VPAs | 5,20,559 (99.3%) |
| Payments banks' share of suspicious VPA activity | ~41% |
| UPI merchant accounts share | ~11% |
| Cyber fraud loss (2022) | ₹2,294.79 crore |
| Amount actually returned to victims | **₹0.57 crore (0.02%)** |
| UPI value FY2025 → FY2030 (projected) | ₹189 lakh cr → ₹485 lakh cr |

**The 0.02% recovery rate is the single most important number in this project.** It proves that *detecting fraud after the money moves is worthless.* Detection must be fast, cross-bank, and pre-emptive.

### 2.3 Regulatory validation

The RBI itself has deployed **MuleHunter.AI** and the **Digital Payments Intelligence Platform (DPIP)**. When the central bank builds its own tool, it is public confirmation that the problem is **open and unsolved** — this is the strongest possible justification for a final-year project.

---

## 3. Why Existing Approaches Fail

| # | Existing approach | Why it fails |
|---|---|---|
| 1 | **Rule engines** (amount thresholds, velocity rules) | Mules deliberately stay under thresholds. A single mule txn looks perfectly normal: ₹40,000 in, ₹39,500 out. |
| 2 | **Single-bank ML / GNN** | Each bank sees ~20% of the laundering chain. Published results: solo-bank models achieve only **0.55–0.62 recall at 5% FPR**. |
| 3 | **Supervised learning** | Ground-truth mule labels arrive 3–6 months late (after police complaints). By then the model and the pattern are both stale. |
| 4 | **Data-pooling consortiums** | Legally blocked by DPDP Act 2023 + RBI data-localisation and confidentiality norms. Banks *cannot* share raw customer data. |
| 5 | **More alerts** | **85–95% of AML alerts are false positives**; only 1–5% lead to a report being filed. A bank processing 10,000 alerts/day burns **~4,500 analyst hours daily** on dead ends — equivalent to 500+ full-time analysts a year. Another alert-generator makes things *worse*. |

> **The research gap MuleNet fills:** *No system today combines cross-institution learning, privacy preservation, label-free training, and analyst-ready explainability in one pipeline.*

---

## 4. Proposed Solution — MuleNet Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                      LAYER 4 — EXPLAIN & ACT                         │
│   GNNExplainer → subgraph reasons → LLM writes investigation report  │
│   Output: risk score + evidence + cluster ID + recommended action    │
└──────────────────────────────▲───────────────────────────────────────┘
                               │
┌──────────────────────────────┴───────────────────────────────────────┐
│                 LAYER 3 — TEMPORAL GRAPH ENCODER                     │
│   Time-aware GNN (TGN / GraphSAGE + time-decay edges)                │
│   Captures: holding-time, fan-in/out bursts, dormancy→activation     │
└──────────────────────────────▲───────────────────────────────────────┘
                               │
┌──────────────────────────────┴───────────────────────────────────────┐
│              LAYER 2 — SELF-SUPERVISED ANOMALY HEAD                  │
│   Graph Autoencoder: learns "normal" money flow, flags what it       │
│   cannot reconstruct. NO fraud labels required.                      │
└──────────────────────────────▲───────────────────────────────────────┘
                               │
┌──────────────────────────────┴───────────────────────────────────────┐
│           LAYER 1 — FEDERATED LEARNING ORCHESTRATION                 │
│                                                                      │
│    ┌────────┐   ┌────────┐   ┌────────┐   ┌────────┐                 │
│    │ Bank A │   │ Bank B │   │ Bank C │   │ Bank D │  ← local data   │
│    └───┬────┘   └───┬────┘   └───┬────┘   └───┬────┘    never leaves │
│        │ weights    │ weights    │ weights    │ weights              │
│        └────────────┴─────┬──────┴────────────┘                      │
│                    ┌──────▼───────┐                                  │
│                    │ FedAvg Server│  (+ optional differential privacy)│
│                    └──────────────┘                                  │
└──────────────────────────────────────────────────────────────────────┘
```

### Layer-by-layer detail

#### Layer 1 — Federated Learning (the core novelty)

Each simulated bank trains locally; only **model weights** are transmitted to an aggregation server (FedAvg). Raw transactions, account numbers, and PII never leave the bank.

- **Why it matters:** this is the *only* legally viable way for Indian banks to learn from each other under the DPDP Act.
- **Expected gain:** published federated experiments on mule detection report recall lifts of **+0.02 to +0.07** over solo-bank baselines (e.g. 0.59 → 0.66 at 5% FPR).
- **Optional hardening:** add Gaussian noise to gradients (differential privacy) and report the accuracy-vs-privacy (ε) trade-off curve — this alone is publishable.

#### Layer 2 — Self-Supervised Anomaly Detection

Train a **Graph Autoencoder (GAE)** to reconstruct the transaction graph's structure and node features. Accounts with high reconstruction error = anomalies.

- Removes the label dependency entirely.
- Detects **novel, never-before-seen** mule patterns — the key weakness of supervised models.
- Use the small set of known labels **only for evaluation**, never for training. Say this explicitly in your viva; it is methodologically strong.

#### Layer 3 — Temporal Features

Mule behaviour is defined by **time, not amount**. Engineer these node/edge features:

| Feature | Mule signature |
|---|---|
| `holding_time` = t(out) − t(in) | Seconds to minutes (legit business: hours to days) |
| `pass_through_ratio` = amount_out / amount_in | ≈ 0.90–0.99 |
| `account_age_at_first_large_txn` | Very low (days) |
| `fan_in_24h` / `fan_out_24h` | Sudden burst from many unrelated sources |
| `dormancy_break` | Account inactive for months, then explosive activity |
| `counterparty_novelty` | Almost every counterparty is first-time |
| `round_amount_ratio` | High share of round-number transfers |
| `night_activity_ratio` | Disproportionate 12 AM–5 AM activity |

#### Layer 4 — Explainability & Alert Triage

Run **GNNExplainer** (or attention weights) to extract the subgraph that drove the score, then feed that structured evidence to an LLM to draft the investigation note:

> **Account ID:** `HDFC-XXXX8821` — **Risk: 0.94 (HIGH)**
> **Cluster:** M-2291 (8 linked accounts across 3 banks)
> **Evidence:** account age 4 days; ₹4.2L received from 11 unrelated sources in 26 hours; median holding time 47 seconds; pass-through ratio 0.97; 2 counterparties already flagged.
> **Recommended action:** Freeze cluster M-2291 and file STR.

This directly attacks the 85–95% false-positive problem — the layer that makes the project *deployable*, not just accurate.

---

## 5. Dataset Strategy ⭐ (the part most projects get wrong)

You do **not** need real bank data. Use this three-tier plan.

### Tier 1 — Primary dataset (use this)

**IBM Transactions for Anti-Money Laundering (IT-AML)**
`kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml`

Why it is perfect for MuleNet:

- It **explicitly models multiple banks** — so you can split by `Bank ID` to create genuine federated clients (not an artificial random split). This is a big credibility win.
- Ships in **HI (higher illicit)** and **LI (lower illicit)** variants × small/medium/large. Start with **HI-Small** on your laptop; scale later.
- Realistic class imbalance (LI-Large ≈ 1 laundering txn per 1,750) — matches reality far better than toy datasets.
- Has per-transaction laundering labels for **evaluation only**.
- Fields: source account, destination account, amount, timestamp, currency, payment format, bank IDs.

### Tier 2 — Supplementary

| Dataset | Use for |
|---|---|
| **PaySim** (Kaggle) | Mobile-money style transactions; quick baseline comparison |
| **Elliptic Bitcoin Dataset** | Pre-built graph with node features; great for prototyping the GNN before touching IT-AML |
| **IBM AMLSim** (`github.com/IBM/AMLSim`) | Generator — tune your own laundering typologies if you need specific patterns |

### Tier 3 — Your own mule injector (do this, it's a marks-scorer)

Write a Python script that injects realistic mule typologies into the base data, so you control ground truth precisely:

```python
# Typologies to inject
FAN_IN     # many victims  → one mule
FAN_OUT    # one mule      → many cash-out points
CHAIN      # A → B → C → D → exit  (classic layering)
CYCLE      # money returns to origin (structuring)
SCATTER_GATHER  # split across N mules, recombine at one
```

Parameterise: chain length, holding-time distribution, pass-through ratio, account age, cross-bank hop probability. Your generator becomes a **contribution in its own right** — mention it as one.

### Federated split

```
Split IT-AML by Bank ID → 4 clients (Bank A/B/C/D)
Ensure laundering chains CROSS bank boundaries — this is the whole point.
Each client sees only its own edges; the true chain is visible to nobody.
```

---

## 6. Module-Wise Breakdown

| # | Module | What it does | Deliverable |
|---|---|---|---|
| **M1** | Data Ingestion & Simulator | Load IT-AML, split by bank, inject mule typologies, generate ground truth | `data_loader.py`, `mule_injector.py` |
| **M2** | Graph Construction | Build temporal transaction graph; accounts = nodes, transfers = timestamped edges | `graph_builder.py` (PyTorch Geometric) |
| **M3** | Feature Engineering | Compute all Layer-3 temporal features per node/edge | `features.py` |
| **M4** | Local Model | Temporal GNN + Graph Autoencoder (per-bank trainer) | `model.py`, `local_train.py` |
| **M5** | Federated Orchestrator | Flower client/server, FedAvg, optional DP noise | `fl_client.py`, `fl_server.py` |
| **M6** | Scoring & Clustering | Anomaly score → threshold → community detection (Louvain) → cluster IDs | `scorer.py`, `cluster.py` |
| **M7** | Explainability Engine | GNNExplainer subgraph → structured evidence → LLM report | `explain.py` |
| **M8** | Backend API | REST endpoints: `/score`, `/cluster/{id}`, `/report/{account}`, `/graph` | FastAPI service |
| **M9** | Investigator Dashboard | Interactive money-flow graph, risk table, cluster drill-down, report viewer | React + Cytoscape.js |
| **M10** | Evaluation Suite | Solo vs. federated comparison, PR curves, ablations | `evaluate.py`, results notebook |

---

## 7. Tech Stack

**ML / Backend**

| Layer | Choice |
|---|---|
| Language | Python 3.11 |
| Graph ML | **PyTorch Geometric (PyG)** — GraphSAGE, GAT, GAE |
| Federated Learning | **Flower (`flwr`)** — simplest multi-client simulation, runs on one laptop |
| Explainability | `torch_geometric.explain` (GNNExplainer), SHAP for tabular features |
| Graph algorithms | NetworkX (Louvain community detection) |
| Data | pandas, Polars (for the large IT-AML variants) |
| LLM reports | Any API (Claude / OpenAI) or local Ollama for offline demo |
| API | FastAPI + Uvicorn |
| Store | PostgreSQL (accounts, scores, reports) + Neo4j *(optional, strong demo value)* |

**Frontend**

| Layer | Choice |
|---|---|
| Framework | React + Vite |
| Graph viz | **Cytoscape.js** (best for money-flow networks) or D3.js force layout |
| Charts | Recharts |
| UI | Tailwind CSS + shadcn/ui |
| Realtime | WebSocket for live alert stream in demo |

**Ops**: Docker Compose (one command spins up 4 bank clients + FL server + API + UI). This makes the demo bulletproof.

---

## 8. Four-Month Timeline

### Month 1 — Foundation

| Week | Work |
|---|---|
| 1 | Literature survey (10–12 papers: GNN fraud detection, federated learning in AML, mule typologies). Write problem statement + synopsis. |
| 2 | Download IT-AML HI-Small. EDA notebook: transaction distributions, bank split, class imbalance, laundering pattern inspection. |
| 3 | **M1** — data loader + bank-wise split + mule injector v1 (FAN_IN, CHAIN). |
| 4 | **M2** — graph construction in PyG. Visualise a small subgraph in NetworkX to sanity-check. |

**Milestone:** Working graph pipeline + EDA report. ✅

### Month 2 — Core ML

| Week | Work |
|---|---|
| 5 | **M3** — full temporal feature set; verify features actually separate mules (boxplots). |
| 6 | **M4a** — baseline models: Logistic Regression, XGBoost on tabular features. *Record these numbers — you need them for comparison.* |
| 7 | **M4b** — GraphSAGE / GAT supervised GNN. Compare vs. baselines. |
| 8 | **M4c** — Graph Autoencoder (self-supervised). Evaluate label-free detection quality. |

**Milestone:** Centralised model beats tabular baselines. ✅

### Month 3 — The Novelty

| Week | Work |
|---|---|
| 9 | **M5a** — Flower setup; 4 clients on one machine; verify federated training loop runs. |
| 10 | **M5b** — Federated GNN training. **Run the headline experiment: solo-bank vs. federated recall.** |
| 11 | **M6** — anomaly scoring, thresholding, Louvain clustering into mule rings. Optional: differential privacy ablation (ε sweep). |
| 12 | **M7** — GNNExplainer + LLM report generation. |

**Milestone:** Federated model measurably beats every solo model. **This is your paper.** ✅

### Month 4 — Product & Polish

| Week | Work |
|---|---|
| 13 | **M8** — FastAPI backend, all endpoints, Dockerised. |
| 14 | **M9a** — React dashboard: account list, risk scores, filters. |
| 15 | **M9b** — Cytoscape money-flow graph with cluster highlighting + report panel. Live alert stream. |
| 16 | **M10** — full evaluation suite, ablation table, report writing, demo rehearsal, presentation deck. |

**Milestone:** End-to-end demo + thesis + (optionally) conference paper submission. 🏆

---

## 9. Evaluation — Get This Right

⚠️ **Never report plain accuracy.** With 1-in-1,750 fraud, a model predicting "everything is clean" scores 99.94% accuracy. Panels catch this immediately.

Use these instead:

| Metric | Why |
|---|---|
| **Minority-class F1** | Recommended by the IT-AML paper authors for exactly this imbalance |
| **Recall @ fixed FPR (1%, 5%)** | The operational metric — how many mules caught at an alert volume the bank can actually staff |
| **PR-AUC** (not ROC-AUC) | ROC-AUC is misleadingly optimistic on imbalanced data |
| **Precision@k** | Of the top 100 flagged accounts, how many are real mules? Directly maps to analyst workload |
| **Cluster purity / ring-level recall** | Did you catch the *whole* ring or just one node? Rings matter more than individuals |
| **Time-to-detection** | Hops of laundering completed before the alert fires. Lower = more money recoverable |

### The headline experiment table (build this early, it carries your whole defence)

| Setup | Recall @ 5% FPR | PR-AUC | Minority F1 |
|---|---|---|---|
| Bank A solo | | | |
| Bank B solo | | | |
| Bank C solo | | | |
| Bank D solo | | | |
| **MuleNet (federated)** | | | |
| Centralised upper bound *(illegal in practice)* | | | |

The story you want: **federated sits close to the centralised upper bound while every solo model sits far below.** That single table is the entire thesis.

---

## 10. Demo Script for Viva (8 minutes)

1. **(1 min) The hook.** "₹2,294 crore stolen. ₹0.57 crore returned. 0.02%. Here's why."
2. **(1 min) Show the blindness.** Open dashboard as Bank A. The mule account looks completely normal. Switch to Bank B — also normal. *Nobody can see the chain.*
3. **(2 min) Federated training live.** Docker Compose up. Show 4 clients training, weights flowing to the server, **and prove no transaction data crosses the wire** (log the payloads — this is the money shot).
4. **(2 min) The reveal.** Same account, now scored by MuleNet: risk 0.94, and the Cytoscape graph animates the full cross-bank ring lighting up.
5. **(1 min) The report.** Show the auto-generated investigation note. "This is what an analyst receives — not an alert, a case."
6. **(1 min) The numbers.** Show the comparison table from §9.

---

## 11. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| IT-AML large variants won't fit in RAM | Start with **HI-Small**; use Polars + node sampling (GraphSAGE neighbour sampling) |
| Federated training is slow | Simulate all 4 clients on one machine via Flower's simulation mode; reduce rounds, small hidden dims |
| Self-supervised model underperforms | Fall back to a **hybrid**: GAE anomaly score as an extra feature into a lightly-supervised classifier. Report both honestly. |
| No GPU | Google Colab / Kaggle free GPU for training; export weights and run inference on laptop for the demo |
| LLM API unavailable during demo | Pre-generate reports and cache them; or use local Ollama. **Never let the demo depend on live internet.** |
| Scope creep | Layers 1–3 are the core. Layer 4 and Neo4j are stretch. Ship the core first. |

---

## 12. Stretch Goals (if you're ahead)

- **Differential privacy sweep** — plot detection performance vs. privacy budget ε. Highly publishable.
- **Identity graph layer** — link accounts by shared device fingerprint / IP / geolocation to catch mule rings **before** money moves (prevention, not detection).
- **Mule-recruitment NLP** — classifier over Telegram/job-ad text ("rent your bank account, earn ₹15,000/month") to flag recruitment campaigns upstream.
- **Adversarial robustness** — can a fraudster evade MuleNet by slowing down transfers? Measure the cost imposed on the attacker.
- **Real-time streaming** — Kafka ingestion with incremental graph updates.

---

## 13. Suggested Project Title Options

1. *MuleNet: Privacy-Preserving Federated Graph Learning for Cross-Institutional Money Mule Detection*
2. *Seeing the Whole Chain: Federated Temporal Graph Neural Networks for Mule Account Ring Detection*
3. *Label-Free Mule Detection at Scale: A Federated Self-Supervised Graph Approach for Indian Digital Payments*

---

## 14. References

**Problem & statistics**

- India's Digital Fraud Network Expands: 524,000 Mule Accounts Flagged in March 2026 — https://the420.in/india-mule-accounts-upi-fraud-march-2026-report/
- Mule accounts decoded: The hidden banking layer behind cybercrime — Business Standard — https://www.business-standard.com/finance/news/what-are-mule-accounts-cybercrime-banking-layer-india-fraud-rbi-126062400855_1.html
- 2026 Fraud Trends Banks Must Prepare For — ACI Worldwide — https://www.aciworldwide.com/blog/2026-fraud-trends-banks-must-prepare-for
- AML False Positive Rates 2026 Report — Facctum — https://www.facctum.com/blog/aml-false-positive-report
- RBI's New UPI Rules 2026 & "Friction-by-Design" — https://www.practicemock.com/blog/rbi-1-hour-upi-rule-2026/

**Method**

- Detecting Mule Account Fraud with Federated Learning — RBC Borealis — https://rbcborealis.com/research-blogs/detecting-mule-account-fraud-with-federated-learning/
- A Privacy-Preserving Federated Learning Model for Money Laundering Detection — SN Computer Science (Springer) — https://link.springer.com/article/10.1007/s42979-025-04112-z
- Federated Learning in AML: A Transformational Technology — Fincrime Central — https://fincrimecentral.com/federated-learning-benefits-aml-data-privacy/

**Data & tools**

- Realistic Synthetic Financial Transactions for Anti-Money Laundering Models (IT-AML paper) — https://arxiv.org/html/2306.16424v1
- IBM AML-Data — https://github.com/IBM/AML-Data
- IBM Transactions for AML (Kaggle) — https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
- IBM AMLSim generator — https://github.com/IBM/AMLSim
- Flower Federated Learning Framework — https://flower.ai/docs/framework/
- PyTorch Geometric — https://pytorch-geometric.readthedocs.io/

---

*Blueprint prepared 20 August 2026.*
