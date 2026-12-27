import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { GeoJSON, MapContainer } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import './styles.css';

/* ---------------------------------------------------------------------------
   NER-LAMP - scenario-based warning demonstration (Arunachal Pradesh, SIH 2026)
   Offline demo: previous states/changes are recomputed against the static
   scenario data bundle served from /data. No external tile service is used.
--------------------------------------------------------------------------- */

/* ---- pure engine (mirrors scenario_engine.py) ---- */

function valueAt(pts, vals, p) {
  for (let i = 0; i < pts.length - 1; i++) {
    if (p >= pts[i] && p <= pts[i + 1]) {
      const t = (p - pts[i]) / (pts[i + 1] - pts[i]);
      return pts[i + 1] > pts[i] ? vals[i] + t * (vals[i + 1] - vals[i]) : vals[i];
    }
  }
  return p <= pts[0] ? vals[0] : vals[vals.length - 1];
}

function positionOf(value, pts, vals) {
  if (value == null || !isFinite(value)) return null;
  if (value <= vals[0]) return 1;
  if (value >= vals[vals.length - 1]) return 99;
  for (let i = 0; i < vals.length - 1; i++) {
    if (value >= vals[i] && value <= vals[i + 1]) {
      const denom = vals[i + 1] - vals[i];
      const frac = denom > 0 ? (value - vals[i]) / denom : 0;
      return pts[i] + frac * (pts[i + 1] - pts[i]);
    }
  }
  return 50;
}

function classifyAll(zones, meta, r24, r72, preset) {
  const presets = meta.presets || {};
  return zones.features.map((f) => {
    const p = f.properties;
    const pts = p.cdf_pts;
    let r24mm = null, r72mm = null;
    if (preset && presets[preset] != null) {
      const q = presets[preset] * 100;
      r24mm = valueAt(pts, p.r24_cdf, q);
      r72mm = valueAt(pts, p.r72_cdf, q);
    } else {
      r24mm = r24 != null && isFinite(r24) ? r24 : null;
      r72mm = r72 != null && isFinite(r72) ? r72 : null;
    }
    const pct24 = r24mm != null ? positionOf(r24mm, pts, p.r24_cdf) : null;
    const pct72 = r72mm != null ? positionOf(r72mm, pts, p.r72_cdf) : null;
    const arr = [pct24, pct72].filter((x) => x != null);
    const pctl = arr.length ? Math.max(...arr) : null;   // 0..99 percentile units
    const pctFrac = pctl != null ? pctl / 100 : null;    // 0..1 for the bands
    const sevOrd = meta.severity_order || ['NORMAL', 'WATCH', 'WARNING', 'HIGH'];
    let sev = 'NORMAL';
    if (pctFrac != null) {
      for (const name of sevOrd) {
        const b = meta.severity_bands[name];
        if (pctFrac >= b.min_pctl && pctFrac < b.max_pctl) { sev = name; break; }
      }
      if (pctFrac >= meta.severity_bands[sevOrd[sevOrd.length - 1]].min_pctl) sev = sevOrd[sevOrd.length - 1];
    }
    const prio = priorityFor(meta, sev, p.susc_class);
    return {
      id: p.zone_id, p, pts,
      r24mm, r72mm, pct24, pct72, pctl, sev, prio,
      sevIdx: sevOrd.indexOf(sev), prioIdx: (meta.priority_order || sevOrd).indexOf(prio),
    };
  });
}

function priorityFor(meta, sev, susc) {
  const m = meta.priority_matrix || {};
  return m[`${sev} x ${susc}`] || sev;
}

function priorityColor(meta, prio) {
  const sev = meta.severity_bands;
  if (sev[prio]) return sev[prio].color;
  const ord = (meta.priority_order || []);
  for (const name of ord) if (sev[name]) return sev[name].color;
  return '#4f8a63';
}

/* ---- tab content components ---- */

function Legend({ meta, counts, affected }) {
  const ord = meta.priority_order || [];
  return (
    <div className="legend">
      <p className="legend-title">DEMONSTRATION PRIORITY</p>
      {ord.map((name) => (
        <div className="legend-row" key={name}>
          <span className="swatch" style={{ background: priorityColor(meta, name) }} />
          <b>{name}</b>
          <em>{counts[name] ?? 0} zones</em>
        </div>
      ))}
      <p className="legend-note">Affected (WATCH or above): <b>{affected}</b> zones</p>
    </div>
  );
}

function KPIs({ meta, counts, affectedLabel }) {
  return (
    <div className="kpis">
      {(['NORMAL', 'WATCH', 'WARNING', 'HIGH']).map((k) => (
        <article key={k}>
          <span style={{ color: priorityColor(meta, k) }}>{k}</span>
          <b>{counts[k] ?? 0}</b><em>zones</em>
        </article>
      ))}
      <article className="kpi-total">
        <span>AFFECTED</span><b>{affectedLabel}</b><em>WATCH or above</em>
      </article>
    </div>
  );
}

function ScenarioControls({ meta, preset, setPreset, r24, setR24, r72, setR72, onCommit, disabled }) {
  return (
    <div className="controls">
      <div className="preset-row">
        {Object.entries(meta.presets || {}).map(([key, q]) => (
          <button key={key}
            className={preset === key ? 'selected' : ''}
            onClick={() => { setPreset(key); setR24(''); setR72(''); }}>
            {key}<small>P{Math.round(q * 100)}</small>
          </button>
        ))}
      </div>
      <div className="manual-row">
        <label>Manual 24-h rainfall (mm):
          <input type="number" min="0" step="1" value={r24}
            onChange={(e) => { setR24(e.target.value); setPreset(null); }} />
        </label>
        <label>Manual 72-h rainfall (mm):
          <input type="number" min="0" step="1" value={r72}
            onChange={(e) => { setR72(e.target.value); setPreset(null); }} />
        </label>
        <button className="commit" onClick={onCommit} disabled={disabled}>Commit as new baseline</button>
        <button className="ghost" onClick={() => { setPreset(null); setR24(''); setR72(''); }}>
          Reset
        </button>
      </div>
      <p className="controls-note">
        Rain values are compared against each zone's OWN 2018–2022 IMERG distribution.
        Preset = that zone's historical P{['', '50', '75', '90', '95'][preset === 'NORMAL' ? 1 : ({ HEAVY: 2, VERY_HEAVY: 3, EXTREME: 4 })[preset] || 1]} rainfall.
      </p>
    </div>
  );
}

function Timeline({ meta, active, onStep, disabled }) {
  const steps = (meta.timeline && meta.timeline.steps) || [];
  const playing = false;
  return (
    <div className="timeline">
      <p className="timeline-title">Scenario timeline - {meta.timeline ? meta.timeline.name : ''}</p>
      <div className="timeline-steps">
        {steps.map((s, i) => (
          <button key={i} className={active === i ? 'active' : ''} onClick={() => onStep(i)}>
            <b>H+{s.hour}</b><span>{s.label}</span><em>{s.r24_mm} mm/24h</em>
          </button>
        ))}
      </div>
      <p className="timeline-note">{meta.timeline ? meta.timeline.note : ''}</p>
    </div>
  );
}

function SaturationHint({ results, counts, affected }) {
  if (affected < 737) return null;
  const maxP95 = Math.max(...results.map((r) => r.p.r24_p95));
  const minP95 = Math.min(...results.map((r) => r.p.r24_p95));
  return (
    <div className="hint">
      <b>Everything is HIGH - that is the correct answer here.</b> This rainfall exceeds
      the {Math.round(minP95)}–{Math.round(maxP95)} mm range that covers the historical
      <b> 95th percentile of every zone</b> (2018–2022). So the whole state escalates by design.
      Try <b>10–40 mm</b> to see the spread between more- and less-exposed zones.
    </div>
  );
}

function ZoneTable({ rows, meta, selected, onSelect }) {
  const [filter, setFilter] = useState('ALL');
  const ord = meta.priority_order || [];
  const minIdx = filter === 'ALL' ? 0 : ord.indexOf(filter);
  const shown = rows.filter((r) => r.prioIdx >= minIdx);
  return (
    <div className="zonetable">
      <div className="ztoolbar">
        <span><b>{shown.length}</b> zones shown</span>
        <select value={filter} onChange={(e) => setFilter(e.target.value)}>
          <option value="ALL">All priorities</option>
          {ord.map((o) => <option key={o} value={o}>{o} only</option>)}
        </select>
      </div>
      <table>
        <thead>
          <tr>
            <th>Zone</th><th>Area km²</th><th>R24 in (mm)</th>
            <th>P75</th><th>P90</th><th>P95</th>
            <th>Hist. percentile</th><th>Severity</th><th>Susceptibility</th><th>Priority</th>
          </tr>
        </thead>
        <tbody>
          {shown.map((r) => (
            <tr key={r.id} className={selected === r.id ? 'sel' : ''} onClick={() => onSelect(r.id)}>
              <td><b>{r.id}</b></td>
              <td>{Number(r.p.area_km2).toFixed(0)}</td>
              <td>{r.r24mm != null ? r.r24mm.toFixed(1) : '-'}</td>
              <td>{Number(r.p.r24_p75).toFixed(1)}</td>
              <td>{Number(r.p.r24_p90).toFixed(1)}</td>
              <td>{Number(r.p.r24_p95).toFixed(1)}</td>
              <td>{r.pctl != null ? `${r.pctl.toFixed(1)} pc` : '-'}</td>
              <td><span className="chip" style={{ background: priorityColor(meta, r.sev) }}>{r.sev}</span></td>
              <td>{r.p.susc_class}<em className="tiny">({Number(r.p.susc_score).toFixed(2)})</em></td>
              <td><span className="chip" style={{ background: priorityColor(meta, r.prio) }}>{r.prio}</span></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ZoneDetail({ row, meta }) {
  if (!row) return <div className="zone-detail empty">Select a zone on the map or in the table.</div>;
  const p = row.p;
  const label = (v, unit) => v != null ? `${Number(v).toFixed(1)} ${unit}` : '-';
  return (
    <div className="zone-detail">
      <p className="eyebrow">ZONE DETAIL - SCENARIO-BASED DEMONSTRATION</p>
      <h3>{row.id}</h3>
      <div className="zgrip">
        <div><span>Hypothetical R24</span><b>{label(row.r24mm, 'mm')}</b></div>
        <div><span>Historical P75 / P90 / P95</span><b>{label(p.r24_p75, '')} / {label(p.r24_p90, '')} / {label(p.r24_p95, '')} mm</b></div>
        <div><span>Position in zone history</span><b>{row.pctl != null ? `${row.pctl.toFixed(1)}th pct` : '-'}</b></div>
        <div><span>Rainfall severity</span><b style={{ color: priorityColor(meta, row.sev) }}>{row.sev}</b></div>
        <div><span>Baseline susceptibility</span><b>{p.susc_class} ({Number(p.susc_score).toFixed(2)})</b></div>
        <div><span>Final demo warning level</span><b style={{ color: priorityColor(meta, row.prio) }}>{row.prio}</b></div>
      </div>
      <p className="zd-note">
        Area {Number(p.area_km2).toFixed(1)} km² · mean slope {Number(p.dem_slope_deg).toFixed(1)}° ·
        mean TRI {Number(p.dem_tri).toFixed(0)} · dominant geology {p.geology_class}
        · mean daily rain {Number(p.rain_mean).toFixed(1)} mm · CV {Number(p.rain_cv).toFixed(2)}
      </p>
      <p className="banner-inline">SCENARIO-BASED DEMONSTRATION - NOT A VALIDATED TRIGGER</p>
    </div>
  );
}

function StatusTable({ meta }) {
  const rows = (meta.credibility && meta.credibility.phase2_status) || [];
  return (
    <table className="status">
      <thead><tr><th>Phase 2 evidence item</th><th>Status</th></tr></thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.item}>
            <td>{r.item}</td>
            <td className={r.status.startsWith('NOT') ? 'bad' : 'good'}>{r.status}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Methodology({ meta }) {
  const cred = meta.credibility || {};
  return (
    <section className="methodology">
      <p className="eyebrow">METHODOLOGY &amp; LIMITATIONS</p>
      <h2>What this demonstration does and does not claim.</h2>
      <div className="notice">{cred.notice || ''}</div>
      <div className="notice warn">{cred.limitations || ''}</div>
      <h3>Phase 2 evidence status</h3>
      <StatusTable meta={meta} />
      <h3>Rainfall severity bands</h3>
      <p>Each zone is compared with its own historical distribution (2018–2022 IMERG, per-zone daily series). Bands:</p>
      <ul className="bandlist">
        {(meta.severity_order || []).map((name) => (
          <li key={name}>
            <span className="swatch" style={{ background: meta.severity_bands[name].color }} />
            {name} = position in zone history from {Math.round(meta.severity_bands[name].min_pctl * 100)}th to {Math.round(meta.severity_bands[name].max_pctl * 100)}th percentile.
          </li>
        ))}
      </ul>
      <h3>Combination matrix (rainfall severity × susceptibility)</h3>
      <div className="matrix">
        <table>
          <thead><tr><th>Severity \ Susceptibility</th>{['LOW', 'MODERATE', 'HIGH'].map((s) => <th key={s}>{s}</th>)}</tr></thead>
          <tbody>
            {(meta.severity_order || []).map((sev) => (
              <tr key={sev}>
                <th>{sev}</th>
                {['LOW', 'MODERATE', 'HIGH'].map((s) => {
                  const prio = (meta.priority_matrix || {})[`${sev} x ${s}`] || sev;
                  return <td key={s}><span className="chip" style={{ background: meta.severity_bands[prio] ? meta.severity_bands[prio].color : '#888' }}>{prio}</span></td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h3>Susceptibility index</h3>
      <p>{meta.susceptibility ? meta.susceptibility.explanation : ''} Weights: {JSON.stringify(meta.susceptibility ? meta.susceptibility.weights : {})}. Binned: LOW &lt; 0.6, MODERATE &lt; 0.85, HIGH ≥ 0.85.</p>
      <h3>Data</h3>
      <p>{meta.data_note || ''}</p>
      <div className="notice">{cred.banner ? `${cred.banner}. Every scenario panel is a demonstration; the prototype does not issue operational warnings.` : ''}</div>
    </section>
  );
}

/* ---- app ---- */

function App() {
  const [zones, setZones] = useState(null);
  const [meta, setMeta] = useState(null);
  const [tab, setTab] = useState('scenario');
  const [r24, setR24] = useState('');
  const [r72, setR72] = useState('');
  const [preset, setPreset] = useState('HEAVY');
  const [selected, setSelected] = useState(null);
  const [applied, setApplied] = useState(null);
  const [timelineStep, setTimelineStep] = useState(null);

  useEffect(() => {
    Promise.all([
      fetch('/data/scenario_zones.geojson').then((r) => r.json()),
      fetch('/data/scenario_meta.json').then((r) => r.json()),
    ]).then(([z, m]) => {
      setZones(z); setMeta(m);
      setPreset(m.presets && m.presets.HEAVY ? 'HEAVY' : 'NORMAL');
    });
  }, []);

  const results = useMemo(() => {
    if (!zones || !meta) return [];
    const manual24 = r24 === '' ? null : Number(r24);
    const manual72 = r72 === '' ? null : Number(r72);
    return classifyAll(zones, meta, manual24, manual72, preset);
  }, [zones, meta, r24, r72, preset]);

  const counts = useMemo(() => {
    const c = { NORMAL: 0, WATCH: 0, WARNING: 0, HIGH: 0 };
    results.forEach((r) => { c[r.prio] = (c[r.prio] || 0) + 1; });
    return c;
  }, [results]);

  const affected = useMemo(
    () => (counts.WATCH || 0) + (counts.WARNING || 0) + (counts.HIGH || 0),
    [counts]
  );

  const sortedRows = useMemo(
    () => [...results].sort((a, b) => b.prioIdx - a.prioIdx || (b.pctl || 0) - (a.pctl || 0)),
    [results]
  );

  const crossed = useMemo(() => {
    if (!applied || !results.length) return [];
    return results.filter((r, i) => {
      const prev = applied.snapshot && applied.snapshot[i];
      return prev && r.prioIdx > prev.prioIdx;
    });
  }, [applied, results]);

  const commitBaseline = () => {
    if (!zones || !meta) return;
    setApplied({ label: scenarioLabel(), snapshot: results.map((r) => r.prioIdx) });
  };

  const scenarioLabel = () => {
    if (preset) return `Preset ${preset}`;
    const a = r24 !== '' ? `${Number(r24).toFixed(0)} mm/24h` : '';
    const b = r72 !== '' ? `${Number(r72).toFixed(0)} mm/72h` : '';
    return [a, b].filter(Boolean).join(' · ') || 'Reset (no rain)';
  };

  useEffect(() => { if (results.length && !applied) commitBaseline(); }, [results, applied]);

  const stepTimeline = (i) => {
    const step = meta.timeline.steps[i];
    setTimelineStep(i);
    setPreset(null);
    setR24(String(step.r24_mm));
    setR72('');
    setApplied({ label: `${step.label} (H+${step.hour})`, snapshot: results.map((r) => r.prioIdx) });
  };

  const styleZone = (feature) => {
    const r = results.find((x) => x.id === feature.properties.zone_id);
    const prio = r ? r.prio : 'NORMAL';
    const isCrossed = crossed.some((c) => c.id === feature.properties.zone_id);
    return {
      fillColor: priorityColor(meta, prio),
      color: isCrossed ? '#111' : '#eff4e9',
      weight: isCrossed ? 1.6 : 0.55,
      dashArray: isCrossed ? '7 5' : null,
      fillOpacity: 0.82,
    };
  };

  const onEachZone = (feature, layer) => {
    layer.on('click', () => setSelected(feature.properties.zone_id));
    layer.bindTooltip(`${feature.properties.zone_id} · ${feature.properties.susc_class} susceptibility`);
  };

  const selectedRow = results.find((r) => r.id === selected) || null;

  return (
    <main>
      <nav>
        <div className="brand"><span>⛰</span><div><strong>NER-LAMP</strong><small>NORTHEAST LANDSLIDE ASSESSMENT &amp; MONITORING PROTOTYPE</small></div></div>
        <div className="navlinks">
          {['scenario', 'maptable', 'methodology', 'overview'].map((k) => (
            <button key={k} className={tab === k ? 'active' : ''} onClick={() => setTab(k)}>
              {k === 'maptable' ? 'Map & zones' : k.charAt(0).toUpperCase() + k.slice(1)}
            </button>
          ))}
        </div>
        <div className="status">● RESEARCH DEMONSTRATION</div>
      </nav>

      {meta && <div className="banner"><b>SCENARIO-BASED DEMONSTRATION</b> · {meta.credibility.notice}</div>}

      {tab === 'scenario' && (meta && zones ? (
        <section className="scenario">
          <header>
            <p className="eyebrow">PHASE 2C · INTERACTIVE RAINFALL SCENARIO ENGINE</p>
            <h2>What zones would escalate in <em>{scenarioLabel()}</em>?</h2>
            <p className="lede">Enter rainfall amounts or pick a preset. Every zone is scored against its own historical IMERG
              distribution and terrain susceptibility, producing a <b>demonstration</b> priority - not a forecast.</p>
          </header>

          <ScenarioControls meta={meta} preset={preset} setPreset={setPreset}
            r24={r24} setR24={setR24} r72={r72} setR72={setR72}
            onCommit={commitBaseline} disabled={!zones} />

          <KPIs meta={meta} counts={counts} affectedLabel={affected} />

          <SaturationHint results={results} counts={counts} affected={affected} />

          <div className="map-layout">
            <div className="mapframe">
              {zones && meta ? (
                <MapContainer key={`${r24}:${r72}:${preset}:${crossed.length}`} center={[28.15, 94.2]} zoom={8} scrollWheelZoom>
                  <GeoJSON data={zones} style={styleZone} onEachFeature={onEachZone} />
                </MapContainer>
              ) : <div className="loading">Loading scenario zone bundle…</div>}
              <Legend meta={meta} counts={counts} affected={affected} />
            </div>
            <aside>
              <ZoneDetail row={selectedRow} meta={meta} />
            </aside>
          </div>

          {crossed.length > 0 && (
            <div className="crossed">
              <p className="eyebrow">ZONES THAT CROSSED A SEVERITY BOUNDARY</p>
              <p>Compared with the last committed scenario ({applied && applied.label}): <b>{crossed.length}</b> zones escalated their demonstration warning level.</p>
              <div className="crossed-chips">
                {crossed.slice(0, 18).map((c) => (
                  <span key={c.id} className="chip" style={{ background: priorityColor(meta, c.prio) }}>
                    {c.id} → {c.prio} <em>({Number(c.pctl).toFixed(0)} pc)</em>
                  </span>
                ))}
                {crossed.length > 18 && <span className="chip more">…{crossed.length - 18} more</span>}
              </div>
            </div>
          )}

          <Timeline meta={meta} active={timelineStep} onStep={stepTimeline} disabled={!meta} />

          <div className="panel-note">
            <b>SCENARIO-BASED DEMONSTRATION</b> - severity levels are rainfall-regime categories, NOT validated trigger
            thresholds and NOT landslide probabilities. The timeline is a simulation, not a historical reconstruction.
          </div>
        </section>
      ) : <div className="loading page">Loading NER-LAMP scenario data bundle…</div>)}

      {tab === 'maptable' && (meta && zones ? (
        <section className="maptable">
          <p className="eyebrow">ZONE-LEVEL WARNING TABLE</p>
          <h2>Trigger event detail per zone ({results.length} zones)</h2>
          <div className="map-mini">
            {zones && meta ? (
              <MapContainer key={`mini:${r24}:${r72}:${preset}`} center={[28.15, 94.2]} zoom={8} scrollWheelZoom>
                <GeoJSON data={zones} style={styleZone} onEachFeature={onEachZone} />
              </MapContainer>
            ) : <div className="loading">Loading…</div>}
          </div>
          <ZoneTable rows={sortedRows} meta={meta} selected={selected} onSelect={setSelected} />
          {selectedRow && <div className="map-sel-detail"><ZoneDetail row={selectedRow} meta={meta} /></div>}
        </section>
      ) : <div className="loading page">Loading…</div>)}

      {tab === 'methodology' && meta && <Methodology meta={meta} />}

      {tab === 'overview' && (
        <>
          <section className="hero">
            <p className="eyebrow">NER-LAMP · ARUNACHAL PRADESH · SIH 2026 · SCENARIO-BASED DEMONSTRATION</p>
            <h1>Zone-specific rainfall regimes,<br />scenario-run warning demonstrations.</h1>
            <p className="lede">Final Phase 1 zone layer (737 zones from 82,519 × 1 km cells) is combined with each zone's
              own 2018–2022 IMERG rainfall distribution. Rainfall scenarios escalate zones along severity bands; terrain
              susceptibility and the combination matrix produce a demonstrated warning priority.</p>
            <button className="cta" onClick={() => setTab('scenario')}>Run a scenario →</button>
          </section>
          <section className="stats">
            {[['737', 'final zones'], ['82,519', '1 km cells'], ['100%', 'cells assigned'], ['0', 'fallback merges']].map(([n, l]) => (
              <article key={l}><b>{n}</b><span>{l}</span></article>
            ))}
          </section>
          <section className="story">
            <div>
              <p className="eyebrow">WHAT THIS PROTOTYPE DELIVERS</p>
              <h2>Evidence-constrained demonstration, not prediction.</h2>
              <p>A 1 km state grid combines terrain, historical IMERG rainfall, land cover, soil and geology. The final zone
                layer is validated (contiguous, complete, above minimum area). The scenario engine then reports, per zone, where
                a rainfall amount sits in that zone's history - and turns it into a demonstration warning level.</p>
            </div>
            <div className="flow">
              <span>82,519 cells</span><i>→</i><span>1,885 baseline zones</span><i>→</i>
              <span>737 final zones</span><i>→</i><span>737 rainfall regimes</span><i>→</i><span>scenario demo</span>
            </div>
          </section>
        </>
      )}

      <footer>NER-LAMP · PHASE 1C ZONING + PHASE 2C SCENARIO DEMONSTRATION · NOT AN OPERATIONAL WARNING SYSTEM · OFFLINE DEMO</footer>
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);