const BASE = "/api";

async function get(path) {
  const r = await fetch(BASE + path);
  if (!r.ok) {
    const body = await r.text();
    throw new Error(`${r.status} ${body}`);
  }
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r.text();
}

export const api = {
  health: () => get("/health"),
  overview: () => get("/overview"),
  alerts: (params = {}) => {
    const q = new URLSearchParams(
      Object.entries(params).filter(([, v]) => v !== null && v !== undefined && v !== "")
    );
    return get(`/alerts?${q}`);
  },
  rings: () => get("/rings"),
  ring: (c) => get(`/rings/${c}`),
  account: (id) => get(`/accounts/${id}`),
  network: (id, hops = 2) => get(`/accounts/${id}/network?hops=${hops}`),
  note: (id) => get(`/accounts/${id}/note`),
};
