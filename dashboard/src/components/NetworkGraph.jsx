import React, { useEffect, useRef } from "react";
import cytoscape from "cytoscape";

// risk -> colour. same bands the case notes use.
function colour(risk, focus) {
  if (focus) return "#5aa9e6";
  if (risk >= 0.99) return "#e5534b";
  if (risk >= 0.97) return "#e08c3a";
  if (risk >= 0.93) return "#d4b13c";
  return "#4a5563";
}

export default function NetworkGraph({ data, onPick }) {
  const box = useRef(null);
  const cy = useRef(null);

  useEffect(() => {
    if (!box.current || !data) return;

    const elements = [
      ...data.nodes.map((n) => ({
        data: {
          id: n.id,
          label: n.id.slice(0, 4) + "…" + n.id.slice(-4),
          bank: n.bank,
          risk: n.risk,
          colour: colour(n.risk, n.focus),
          size: n.focus ? 34 : 16 + n.risk * 16,
        },
      })),
      ...data.edges.map((e, i) => ({
        data: {
          id: `e${i}`,
          source: e.source,
          target: e.target,
          width: Math.max(1, Math.log10(e.value + 10) - 0.6),
          label: e.n_txn > 1 ? `${e.n_txn}x` : "",
        },
      })),
    ];

    cy.current?.destroy();
    cy.current = cytoscape({
      container: box.current,
      elements,
      style: [
        {
          selector: "node",
          style: {
            "background-color": "data(colour)",
            width: "data(size)",
            height: "data(size)",
            label: "data(label)",
            "font-size": 8,
            color: "#8b98a8",
            "text-valign": "bottom",
            "text-margin-y": 3,
          },
        },
        {
          selector: "edge",
          style: {
            width: "data(width)",
            "line-color": "#39434f",
            "target-arrow-color": "#39434f",
            "target-arrow-shape": "triangle",
            "arrow-scale": 0.6,
            "curve-style": "bezier",
            opacity: 0.75,
          },
        },
        { selector: "node:selected", style: { "border-width": 2, "border-color": "#dfe5ec" } },
      ],
      layout: { name: "cose", animate: false, nodeRepulsion: 9000, idealEdgeLength: 70 },
    });

    if (onPick) cy.current.on("tap", "node", (evt) => onPick(evt.target.id()));

    return () => cy.current?.destroy();
  }, [data, onPick]);

  return (
    <>
      <div id="cy" ref={box} />
      <div className="legend">
        <span><i style={{ background: "#5aa9e6" }} />selected</span>
        <span><i style={{ background: "#e5534b" }} />critical</span>
        <span><i style={{ background: "#e08c3a" }} />high</span>
        <span><i style={{ background: "#d4b13c" }} />medium</span>
        <span><i style={{ background: "#4a5563" }} />not flagged</span>
        <span className="muted">node size = risk · edge width = value moved</span>
      </div>
    </>
  );
}
