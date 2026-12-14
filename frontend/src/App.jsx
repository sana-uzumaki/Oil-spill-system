import React, { useState } from "react";

const API = (import.meta.env.VITE_API_BASE_URL || "https://oil-spill-system-tqn9.onrender.com").replace(/\/$/, "");

function Stat({ label, value, sub }) {
  return <div className="stat"><div className="stat-label">{label}</div><div className="stat-value">{value}</div>{sub && <div className="stat-sub">{sub}</div>}</div>;
}

function Items({ title, items }) {
  return <div className="panel"><div className="card-kicker">{title}</div>{items?.length ? <ul>{items.map((item, i) => <li key={i}>{typeof item === "string" ? item : JSON.stringify(item)}</li>)}</ul> : <p className="muted">No findings returned.</p>}</div>;
}

export default function App() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function analyze() {
    if (!file) return;
    setLoading(true); setError(""); setResult(null);
    const form = new FormData(); form.append("file", file);
    try {
      const response = await fetch(`${API}/api/analyze`, { method: "POST", body: form });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `Analysis failed (HTTP ${response.status})`);
      setResult(payload);
    } catch (e) {
      setError(e instanceof TypeError
        ? `Cannot reach OILTRACE API at ${API}. Check backend deployment and VITE_API_BASE_URL.`
        : (e.message || "Analysis failed."));
    } finally { setLoading(false); }
  }

  const analysis = result?.analysis || {};
  const status = analysis.classification || "not_assessed";
  const statusLabel = status === "possible_oil_slick" ? "POSSIBLE SLICK" : status === "no_clear_visual_evidence" ? "NO CLEAR EVIDENCE" : "INCONCLUSIVE";

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark">◈</div><div><div className="brand-name">OILTRACE</div><div className="brand-sub">MARITIME INTELLIGENCE</div></div></div>
      <div className="nav-title">OPERATIONS</div>
      <div className="nav-btn active"><span>◉</span> Cloud AI Screening</div>
      <div className="sidebar-bottom"><div className="system-card"><div className="live-dot" /><div><b>CLOUD AI ENGINE</b><span>Cloudflare Workers AI</span></div></div><div className="version">NTRO • SIH 2026 prototype</div></div>
    </aside>
    <main className="main">
      <header className="topbar"><div><div className="eyebrow">NATIONAL MARITIME MONITORING</div><h1>Oil Spill Screening</h1></div><div className="top-actions"><label className="upload-btn"><input type="file" accept="image/*" onChange={e => { setFile(e.target.files?.[0] || null); setResult(null); setError(""); }} />+ Upload SAR</label><button className="analyze-btn" disabled={!file || loading} onClick={analyze}>{loading ? "Analysing…" : "Analyse Image"}</button></div></header>
      {error && <div className="error">{error}</div>}
      {!result && <section className="hero-card"><div><div className="hero-kicker">SATELLITE IMAGE → CLOUD AI</div><h2>Screen. Review. Validate.</h2><p>Upload a satellite image for AI-assisted visual screening. This general-purpose vision model does not produce a scientific segmentation mask, georeferenced spill area, spill origin, drift hindcast, or vessel attribution.</p><label className="dropzone"><input type="file" accept="image/*" onChange={e => { setFile(e.target.files?.[0] || null); setResult(null); setError(""); }} /><div className="drop-icon">⇧</div><strong>{file ? file.name : "Drop a satellite image here"}</strong><span>PNG, JPG or WebP • maximum 8 MB</span></label></div><div className="pipeline">{["IMAGE UPLOAD", "CLOUD VISION MODEL", "SCREENING REPORT", "HUMAN VALIDATION"].map((x,i)=><div className="pipeline-item" key={x}><span>0{i+1}</span>{x}</div>)}</div></section>}
      {result && <><section className="stats-grid"><Stat label="SCREENING RESULT" value={statusLabel} sub="Not a confirmed detection" /><Stat label="VISUAL CONFIDENCE" value={`${result.oil_confidence ?? 0}%`} sub="Model-reported confidence only" /><Stat label="AREA" value="Not estimated" sub="Requires calibrated geospatial segmentation" /><Stat label="VESSEL ATTRIBUTION" value="Not assessed" sub="Requires real AIS correlation" /></section>
        <section className="panel"><div className="card-head"><div><div className="card-kicker">CLOUD MODEL REPORT</div><h3>Visual assessment</h3></div><span className="live-pill">{result.provider || "Cloud AI"}</span></div><p>{analysis.operational_warning || "AI screening only. Independent validation required."}</p><div className="muted">Model: {result.model || "Cloud vision model"} · {analysis.analysis_type || "AI visual screening"}</div></section>
        <section className="content-grid"><Items title="VISUAL OBSERVATIONS" items={analysis.visual_observations}/><Items title="LOOK-ALIKES & UNCERTAINTIES" items={analysis.look_alikes_and_uncertainties}/><Items title="RECOMMENDED VALIDATION" items={analysis.recommended_validation}/></section>
        <button className="upload-btn" onClick={() => { setResult(null); setFile(null); }}>New analysis</button>
      </>}
      <footer><span>OILTRACE • Research prototype</span><span>AI screening is not proof of an oil spill or vessel responsibility.</span></footer>
    </main>
  </div>;
}
