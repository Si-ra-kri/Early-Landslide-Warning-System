import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { GeoJSON, MapContainer, TileLayer } from 'react-leaflet';
import type { PathOptions } from 'leaflet';
import type L from 'leaflet';
import { api } from './api';
import { LEVEL_COLORS, SUSC_COLORS, scoreFromInputs } from './scoring';
import type {
  AlertEvent,
  AppMode,
  ComputedZoneResult,
  LatestStatusResponse,
  LevelName,
  MetaResponse,
  RunSummary,
  ScenarioPreset,
  SuscMode,
  ZoneFeature,
  ZonesCollection,
} from './types';

const TOWNS = [
  { name: 'Itanagar', lat: 27.084, lon: 93.605 },
  { name: 'Tawang', lat: 27.586, lon: 91.86 },
  { name: 'Ziro', lat: 27.595, lon: 93.829 },
  { name: 'Pasighat', lat: 28.066, lon: 95.326 },
  { name: 'Tezu', lat: 27.912, lon: 96.16 },
];

const LEVELS: LevelName[] = ['NORMAL', 'WATCH', 'WARNING', 'HIGH'];
const PRESETS: { key: ScenarioPreset; label: string }[] = [
  { key: 'NORMAL', label: 'Normal (P50)' },
  { key: 'HEAVY', label: 'Heavy (P75)' },
  { key: 'VERY_HEAVY', label: 'Very Heavy (P90)' },
  { key: 'EXTREME', label: 'Extreme (P95)' },
  { key: 'CUSTOM', label: 'Custom mm' },
];

function MiniCdfChart({
  zone,
  currentR24,
}: {
  zone: ZoneFeature['properties'];
  currentR24: number | null;
}) {
  const maxVal = Math.max(zone.r24_p99, currentR24 ?? 0, 1);
  const bars = [
    { label: 'P50', val: zone.r24_p50 },
    { label: 'P75', val: zone.r24_p75 },
    { label: 'P90', val: zone.r24_p90 },
    { label: 'P95', val: zone.r24_p95 },
    { label: 'P99', val: zone.r24_p99 },
  ];
  return (
    <div className="cdf-chart" aria-label="Historical R24 rainfall percentiles">
      {bars.map((b) => (
        <div className="cdf-col" key={b.label}>
          <span className="cdf-val">{Math.round(b.val)}</span>
          <div className="cdf-bar-wrap">
            <div
              className="cdf-bar"
              style={{ height: `${Math.max(4, (b.val / maxVal) * 100)}%` }}
            />
          </div>
          <span className="cdf-lbl">{b.label}</span>
        </div>
      ))}
    </div>
  );
}

export default function App() {
  const [zones, setZones] = useState<ZonesCollection | null>(null);
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [latestStatus, setLatestStatus] = useState<LatestStatusResponse | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [alerts, setAlerts] = useState<AlertEvent[]>([]);

  const [loading, setLoading] = useState(true);
  const [waking, setWaking] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [offlineMode, setOfflineMode] = useState(false);

  const [mode, setMode] = useState<AppMode>('live');
  const [mapLayer, setMapLayer] = useState<'priority' | 'susceptibility'>('priority');
  const [suscMode, setSuscMode] = useState<SuscMode>('active');
  const [biasAdjust, setBiasAdjust] = useState(false);
  const [showOsmTiles, setShowOsmTiles] = useState(false);

  const [preset, setPreset] = useState<ScenarioPreset>('HEAVY');
  const [customR24, setCustomR24] = useState(40);
  const [customR72, setCustomR72] = useState(95);

  const [selectedZoneId, setSelectedZoneId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'map' | 'science' | 'ops'>('map');
  const [alertNotice, setAlertNotice] = useState<string | null>(null);
  const [apiKeyInput, setApiKeyInput] = useState('');
  const [geoNotice, setGeoNotice] = useState<string | null>(null);

  const mapRef = useRef<L.Map | null>(null);

  const loadFromApi = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    setWaking(false);
    setOfflineMode(false);
    try {
      const [zData, mData] = await Promise.all([
        api.getZones(() => setWaking(true)),
        api.getMeta(() => setWaking(true)),
      ]);
      setZones(zData);
      setMeta(mData);

      try {
        const [stData, rData, aData] = await Promise.all([
          api.getLatestStatus(),
          api.getRuns(),
          api.getAlerts(),
        ]);
        setLatestStatus(stData);
        setRuns(rData);
        setAlerts(aData);
        if (!stData.has_live_data) setMode('scenario');
      } catch {
        setMode('scenario');
      }
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Unable to reach API.');
    } finally {
      setLoading(false);
      setWaking(false);
    }
  }, []);

  const loadOffline = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const { zones: zData, meta: mData } = await api.getOfflineSnapshot();
      setZones(zData);
      setMeta(mData);
      setLatestStatus(null);
      setOfflineMode(true);
      setMode('scenario');
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Offline snapshot unavailable.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadFromApi();
  }, [loadFromApi]);

  const biasRatio = biasAdjust ? meta?.bias_report?.overall?.ratio_open_meteo_to_imerg ?? null : null;

  const computedMap = useMemo(() => {
    const out = new Map<string, ComputedZoneResult>();
    if (!zones) return out;
    for (const f of zones.features) {
      const liveOverride =
        mode === 'live' && latestStatus?.has_live_data
          ? latestStatus.zones[f.properties.zone_id] ?? f.properties.live ?? null
          : null;
      const scored = scoreFromInputs(
        f,
        meta,
        suscMode,
        preset,
        customR24,
        customR72,
        biasRatio,
        liveOverride,
      );
      out.set(f.properties.zone_id, scored);
    }
    return out;
  }, [zones, meta, mode, latestStatus, suscMode, preset, customR24, customR72, biasRatio]);

  const counts = useMemo(() => {
    const c: Record<LevelName, number> = { NORMAL: 0, WATCH: 0, WARNING: 0, HIGH: 0 };
    computedMap.forEach((v) => {
      c[v.priority] = (c[v.priority] ?? 0) + 1;
    });
    return c;
  }, [computedMap]);

  const selectedFeature = useMemo(() => {
    if (!zones || !selectedZoneId) return null;
    return zones.features.find((f) => f.properties.zone_id === selectedZoneId) ?? null;
  }, [zones, selectedZoneId]);

  const selectedResult = selectedZoneId ? computedMap.get(selectedZoneId) ?? null : null;

  const zoneStyle = useCallback(
    (feature?: GeoJSON.Feature): PathOptions => {
      const zid = (feature?.properties as { zone_id?: string } | undefined)?.zone_id;
      const res = zid ? computedMap.get(zid) : undefined;
      const isSelected = zid && zid === selectedZoneId;
      const fillColor =
        mapLayer === 'susceptibility'
          ? SUSC_COLORS[res?.susc_class ?? 'LOW']
          : LEVEL_COLORS[res?.priority ?? 'NORMAL'];
      return {
        color: isSelected ? '#111827' : 'rgba(255,255,255,0.45)',
        weight: isSelected ? 2.4 : 0.6,
        fillColor,
        fillOpacity: isSelected ? 0.92 : 0.78,
      };
    },
    [computedMap, mapLayer, selectedZoneId],
  );

  const handleFindTown = async (name: string, lat: number, lon: number) => {
    setGeoNotice(null);
    try {
      if (!offlineMode) {
        const lk = await api.lookupZone(lat, lon);
        setSelectedZoneId(lk.zone_id);
        setGeoNotice(`${name} → ${lk.zone_id} (${lk.lookup_method})`);
      } else if (zones) {
        // Nearest centroid fallback when offline
        let best = zones.features[0];
        let bestD = Infinity;
        for (const f of zones.features) {
          const d = (f.properties.centroid_lat - lat) ** 2 + (f.properties.centroid_lon - lon) ** 2;
          if (d < bestD) {
            bestD = d;
            best = f;
          }
        }
        setSelectedZoneId(best.properties.zone_id);
        setGeoNotice(`${name} → nearest zone ${best.properties.zone_id} (offline)`);
      }
      mapRef.current?.setView([lat, lon], 9);
    } catch {
      setGeoNotice(`Could not locate a zone for ${name}.`);
    }
  };

  const handleTestAlert = async () => {
    setAlertNotice(null);
    try {
      const ev = await api.sendTestAlert(
        'Test Alert - Arunachal Prototype',
        'Manual test alert triggered from the web dashboard (research prototype, NOT official).',
        apiKeyInput.trim() || undefined,
      );
      setAlertNotice(`Recorded test alert #${ev.id} - channel: ${ev.channel}, status: ${ev.status}`);
      const refreshed = await api.getAlerts();
      setAlerts(refreshed);
    } catch (err) {
      setAlertNotice(`Test alert failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const season = latestStatus?.season_status ?? meta?.season_status;
  const affected = counts.WATCH + counts.WARNING + counts.HIGH;
  const isSimulatedView = mode === 'scenario' || offlineMode || Boolean(latestStatus?.is_simulated);

  return (
    <div className="app-shell">
      <header className="top-banner" role="banner">
        <div className="banner-inner">
          <div>
            <span className="pill-proto">RESEARCH PROTOTYPE</span>
            <h1>Arunachal Pradesh Landslide Early Warning</h1>
          </div>
          <p className="banner-sub">
            Not an official warning service. Scores are rainfall-percentile bands combined with
            relative susceptibility - not guaranteed landslide probabilities.
          </p>
        </div>
      </header>

      {season && !season.in_monsoon && (
        <div className="notice-bar notice-season" role="status">
          <strong>Off-season ({season.date}):</strong> Historical rainfall baselines only cover{' '}
          {season.baseline_months}. Monsoon-calibrated levels may not apply during dry months.
        </div>
      )}

      {isSimulatedView && (
        <div className="notice-bar notice-sim" role="status">
          <strong>SIMULATED VIEW:</strong>{' '}
          {offlineMode
            ? 'Offline static snapshot loaded (API unreachable). Scenario values are simulated.'
            : mode === 'scenario'
              ? `Showing hypothetical ${preset === 'CUSTOM' ? `custom (R24=${customR24}mm, R72=${customR72}mm)` : preset} scenario - NOT live weather.`
              : 'Latest database run is marked simulated.'}
        </div>
      )}

      {latestStatus?.fallback_used && mode === 'live' && (
        <div className="notice-bar notice-warn" role="status">
          <strong>Fallback active:</strong> The most recent daily ingestion attempt failed. Showing
          last-good data from {latestStatus.observation_date}.
        </div>
      )}

      <nav className="tab-bar" aria-label="Dashboard sections">
        <button
          className={activeTab === 'map' ? 'tab active' : 'tab'}
          onClick={() => setActiveTab('map')}
        >
          Map & Alerts
        </button>
        <button
          className={activeTab === 'science' ? 'tab active' : 'tab'}
          onClick={() => setActiveTab('science')}
        >
          Model & Data Honesty
        </button>
        <button
          className={activeTab === 'ops' ? 'tab active' : 'tab'}
          onClick={() => setActiveTab('ops')}
        >
          Operations & Test Alert
        </button>
      </nav>

      {loading && (
        <div className="state-card">
          <p>{waking ? 'Waking up free-tier API server (takes ~30–60s after sleep)...' : 'Loading 737 Arunachal Pradesh zones...'}</p>
          {waking && (
            <button className="btn-secondary" onClick={loadOffline}>
              Open offline snapshot instead
            </button>
          )}
        </div>
      )}

      {!loading && loadError && !zones && (
        <div className="state-card state-error">
          <p>Could not connect to the backend API: {loadError}</p>
          <div className="btn-row">
            <button className="btn-primary" onClick={loadFromApi}>
              Retry API
            </button>
            <button className="btn-secondary" onClick={loadOffline}>
              Open offline snapshot (simulated demo)
            </button>
          </div>
        </div>
      )}

      {!loading && zones && activeTab === 'map' && (
        <main className="workspace">
          <aside className="controls-panel">
            <div className="kpi-grid">
              {LEVELS.map((lvl) => (
                <div className="kpi" key={lvl}>
                  <span className="kpi-lbl" style={{ color: LEVEL_COLORS[lvl] }}>
                    {lvl}
                  </span>
                  <strong className="kpi-val">{counts[lvl]}</strong>
                </div>
              ))}
            </div>

            <div className="meta-line">
              <span>Affected (WATCH+): <strong>{affected}</strong> / {zones.features.length}</span>
              {mode === 'live' && latestStatus?.observation_date && (
                <span>Data: {latestStatus.observation_date}</span>
              )}
            </div>

            <div className="control-group">
              <label className="group-label">Data Mode</label>
              <div className="segmented">
                <button
                  className={mode === 'live' ? 'seg active' : 'seg'}
                  onClick={() => setMode('live')}
                  disabled={!latestStatus?.has_live_data}
                >
                  Live Daily
                </button>
                <button
                  className={mode === 'scenario' ? 'seg active' : 'seg'}
                  onClick={() => setMode('scenario')}
                >
                  Scenario Sim
                </button>
              </div>
              {mode === 'live' && latestStatus && (
                <p className="help-text">
                  Source: <strong>{latestStatus.source}</strong> · Updated:{' '}
                  {latestStatus.last_good_run_at
                    ? new Date(latestStatus.last_good_run_at).toLocaleString()
                    : 'n/a'}
                  {latestStatus.stale ? ' (stale)' : ''}
                </p>
              )}
            </div>

            {mode === 'scenario' && (
              <div className="control-group">
                <label className="group-label">Hypothetical Rainfall Preset</label>
                <div className="preset-grid">
                  {PRESETS.map((p) => (
                    <button
                      key={p.key}
                      className={preset === p.key ? 'chip active' : 'chip'}
                      onClick={() => setPreset(p.key)}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
                {preset === 'CUSTOM' && (
                  <div className="sliders">
                    <label>
                      R24: <strong>{customR24} mm</strong>
                      <input
                        type="range"
                        min={0}
                        max={220}
                        value={customR24}
                        onChange={(e) => setCustomR24(Number(e.target.value))}
                      />
                    </label>
                    <label>
                      R72: <strong>{customR72} mm</strong>
                      <input
                        type="range"
                        min={0}
                        max={450}
                        value={customR72}
                        onChange={(e) => setCustomR72(Number(e.target.value))}
                      />
                    </label>
                  </div>
                )}
              </div>
            )}

            <div className="control-group">
              <label className="group-label">Map Layer</label>
              <div className="segmented">
                <button
                  className={mapLayer === 'priority' ? 'seg active' : 'seg'}
                  onClick={() => setMapLayer('priority')}
                >
                  Priority
                </button>
                <button
                  className={mapLayer === 'susceptibility' ? 'seg active' : 'seg'}
                  onClick={() => setMapLayer('susceptibility')}
                >
                  Susceptibility
                </button>
              </div>
            </div>

            <div className="control-group">
              <label className="group-label">Susceptibility Source</label>
              <div className="segmented">
                <button
                  className={suscMode === 'active' ? 'seg active' : 'seg'}
                  onClick={() => setSuscMode('active')}
                >
                  Spatial-CV RF
                </button>
                <button
                  className={suscMode === 'baseline' ? 'seg active' : 'seg'}
                  onClick={() => setSuscMode('baseline')}
                >
                  Legacy Index
                </button>
              </div>
            </div>

            <div className="control-group toggles">
              {meta?.bias_report?.overall?.ratio_open_meteo_to_imerg && mode === 'live' && (
                <label className="check-row">
                  <input
                    type="checkbox"
                    checked={biasAdjust}
                    onChange={(e) => setBiasAdjust(e.target.checked)}
                  />
                  <span>
                    Apply IMERG bias factor (÷
                    {meta.bias_report.overall.ratio_open_meteo_to_imerg.toFixed(2)})
                  </span>
                </label>
              )}
              <label className="check-row">
                <input
                  type="checkbox"
                  checked={showOsmTiles}
                  onChange={(e) => setShowOsmTiles(e.target.checked)}
                />
                <span>Show OpenStreetMap basemap</span>
              </label>
            </div>

            <div className="control-group">
              <label className="group-label">Quick Town Lookup</label>
              <div className="preset-grid">
                {TOWNS.map((t) => (
                  <button
                    key={t.name}
                    className="chip"
                    onClick={() => void handleFindTown(t.name, t.lat, t.lon)}
                  >
                    {t.name}
                  </button>
                ))}
              </div>
              {geoNotice && <p className="help-text">{geoNotice}</p>}
            </div>

            <p className="source-note">{meta?.source_mismatch_note}</p>
          </aside>

          <section className="map-stage" aria-label="Arunachal Pradesh zone map">
            <MapContainer
              center={[28.15, 94.55]}
              zoom={7}
              minZoom={6}
              maxZoom={12}
              className="leaflet-box"
              ref={mapRef}
            >
              {showOsmTiles && (
                <TileLayer
                  attribution="&copy; OpenStreetMap contributors"
                  url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                />
              )}
              <GeoJSON
                key={`${mode}-${mapLayer}-${suscMode}-${preset}-${customR24}-${customR72}-${biasAdjust}-${selectedZoneId ?? ''}`}
                data={zones as unknown as GeoJSON.GeoJsonObject}
                style={zoneStyle}
                onEachFeature={(feature, layer) => {
                  const zid = (feature.properties as { zone_id: string }).zone_id;
                  layer.on({
                    click: () => setSelectedZoneId(zid),
                  });
                }}
              />
            </MapContainer>

            <div className="map-legend">
              {mapLayer === 'priority' ? (
                <>
                  <strong>Priority</strong>
                  {LEVELS.map((l) => (
                    <span key={l} className="leg-item">
                      <i style={{ background: LEVEL_COLORS[l] }} />
                      {l}
                    </span>
                  ))}
                </>
              ) : (
                <>
                  <strong>Susceptibility</strong>
                  {(['LOW', 'MODERATE', 'HIGH'] as const).map((s) => (
                    <span key={s} className="leg-item">
                      <i style={{ background: SUSC_COLORS[s] }} />
                      {s}
                    </span>
                  ))}
                </>
              )}
            </div>

            {selectedFeature && selectedResult && (
              <div className="zone-drawer" role="dialog" aria-label="Zone details">
                <div className="drawer-head">
                  <div>
                    <span className="zone-id">{selectedFeature.properties.zone_id}</span>
                    <span
                      className="level-badge"
                      style={{ background: LEVEL_COLORS[selectedResult.priority] }}
                    >
                      {selectedResult.priority}
                    </span>
                  </div>
                  <button
                    className="btn-close"
                    onClick={() => setSelectedZoneId(null)}
                    aria-label="Close zone panel"
                  >
                    ✕
                  </button>
                </div>

                <div className="drawer-stats">
                  <div>
                    <small>R24 (mm)</small>
                    <strong>{selectedResult.r24_mm?.toFixed(1) ?? 'n/a'}</strong>
                  </div>
                  <div>
                    <small>R72 (mm)</small>
                    <strong>{selectedResult.r72_mm?.toFixed(1) ?? 'n/a'}</strong>
                  </div>
                  <div>
                    <small>Percentile</small>
                    <strong>P{selectedResult.pctl_effective?.toFixed(0) ?? 'n/a'}</strong>
                  </div>
                  <div>
                    <small>Today fcst</small>
                    <strong>
                      {selectedResult.r24_forecast_mm != null
                        ? `${selectedResult.r24_forecast_mm.toFixed(1)} mm`
                        : '-'}
                    </strong>
                  </div>
                </div>

                <div className="drawer-meta">
                  <span>Elev: {selectedFeature.properties.dem_elev_m.toFixed(0)} m</span>
                  <span>Slope: {selectedFeature.properties.dem_slope_deg.toFixed(1)}°</span>
                  <span>Area: {selectedFeature.properties.area_km2.toFixed(0)} km²</span>
                  <span>Geo: {selectedFeature.properties.geology_class}</span>
                  <span>
                    Susc: {selectedResult.susc_class} ({selectedResult.susc_label})
                  </span>
                </div>

                <MiniCdfChart
                  zone={selectedFeature.properties}
                  currentR24={selectedResult.r24_mm}
                />
                <p className="help-text">
                  Historical R24 quantiles (NASA IMERG, Jun–Sep 2018–2022). Not a landslide
                  probability.
                </p>
              </div>
            )}
          </section>
        </main>
      )}

      {!loading && activeTab === 'science' && (
        <main className="info-page">
          <section className="card">
            <h2>Spatial Cross-Validation Susceptibility Model</h2>
            {meta?.ml_metrics ? (
              <>
                <p>{meta.ml_metrics.honesty_note}</p>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Spatial-CV ROC-AUC</th>
                        <th>PR-AUC</th>
                        <th>Brier</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>{meta.ml_metrics.baseline_comparison.name}</td>
                        <td>{meta.ml_metrics.baseline_comparison.roc_auc.toFixed(3)}</td>
                        <td>{meta.ml_metrics.baseline_comparison.pr_auc.toFixed(3)}</td>
                        <td>-</td>
                      </tr>
                      {meta.ml_metrics.models_spatial_cv.map((m) => (
                        <tr key={m.model}>
                          <td>
                            <strong>{m.model}</strong>
                            {m.model === meta.ml_metrics?.selected_model ? ' (selected)' : ''}
                          </td>
                          <td>{m.spatial_cv_roc_auc.toFixed(3)}</td>
                          <td>{m.spatial_cv_pr_auc.toFixed(3)}</td>
                          <td>{m.brier_score.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="help-text">
                  Legacy class split:{' '}
                  {JSON.stringify(meta.ml_metrics.baseline_comparison.class_counts)} · New
                  out-of-fold split: {JSON.stringify(meta.ml_metrics.new_class_counts)}
                </p>
              </>
            ) : (
              <p>Run <code>python ml/susceptibility.py</code> to generate metrics.</p>
            )}
          </section>

          <section className="card">
            <h2>NASA IMERG vs Open-Meteo Bias Check</h2>
            {meta?.bias_report ? (
              <>
                <p>{meta.bias_report.interpretation}</p>
                <div className="kpi-grid wide">
                  <div className="kpi">
                    <span className="kpi-lbl">IMERG mean</span>
                    <strong>{meta.bias_report.overall.imerg_mean_mm_day} mm/d</strong>
                  </div>
                  <div className="kpi">
                    <span className="kpi-lbl">Open-Meteo mean</span>
                    <strong>{meta.bias_report.overall.open_meteo_mean_mm_day} mm/d</strong>
                  </div>
                  <div className="kpi">
                    <span className="kpi-lbl">Ratio</span>
                    <strong>{meta.bias_report.overall.ratio_open_meteo_to_imerg}×</strong>
                  </div>
                  <div className="kpi">
                    <span className="kpi-lbl">Pearson r</span>
                    <strong>{meta.bias_report.overall.pearson_r}</strong>
                  </div>
                </div>
              </>
            ) : (
              <p>Run <code>python ml/bias_check.py</code> to generate bias statistics.</p>
            )}
          </section>

          <section className="card">
            <h2>Dated Landslide Inventory Audit (GSI Free-Text Fields)</h2>
            {meta?.dated_events_audit ? (
              <>
                <p>{meta.dated_events_audit.threshold_feasibility.verdict}</p>
                <ul>
                  <li>
                    Arunachal Pradesh:{' '}
                    <strong>{meta.dated_events_audit.arunachal_pradesh.distinct_valid_dates}</strong>{' '}
                    distinct valid dates across{' '}
                    <strong>{meta.dated_events_audit.arunachal_pradesh.unique_slides_with_date}</strong>{' '}
                    slides
                  </li>
                  <li>
                    Northeast India:{' '}
                    <strong>{meta.dated_events_audit.northeast_india.distinct_valid_dates}</strong>{' '}
                    distinct valid dates across{' '}
                    <strong>{meta.dated_events_audit.northeast_india.unique_slides_with_date}</strong>{' '}
                    slides
                  </li>
                </ul>
                <p className="help-text">
                  Verified Arunachal dates:{' '}
                  {meta.dated_events_audit.arunachal_pradesh.dates.join(', ')}
                </p>
              </>
            ) : (
              <p>Run <code>python ml/dated_events_audit.py</code> to generate audit.</p>
            )}
          </section>
        </main>
      )}

      {!loading && activeTab === 'ops' && (
        <main className="info-page">
          <section className="card">
            <h2>Send Test Alert</h2>
            <p className="help-text">
              Uses <code>ALERT_WEBHOOK_URL</code> (supports free <code>ntfy.sh</code> push alerts,
              Slack, or Discord). Without a webhook configured, logs cleanly to the database.
            </p>
            <div className="btn-row">
              <input
                type="password"
                placeholder="Optional X-API-Key (if set in prod)"
                value={apiKeyInput}
                onChange={(e) => setApiKeyInput(e.target.value)}
                className="text-input"
                disabled={offlineMode}
              />
              <button className="btn-primary" onClick={handleTestAlert} disabled={offlineMode}>
                Send Test Alert
              </button>
            </div>
            {alertNotice && <p className="help-text">{alertNotice}</p>}
          </section>

          <section className="card">
            <h2>Recent Ingestion Runs</h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Status</th>
                    <th>Source</th>
                    <th>Date</th>
                    <th>Zones</th>
                    <th>Fallback</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.length === 0 ? (
                    <tr>
                      <td colSpan={6}>No ingestion runs recorded yet.</td>
                    </tr>
                  ) : (
                    runs.map((r) => (
                      <tr key={r.id}>
                        <td>#{r.id}</td>
                        <td>{r.status}</td>
                        <td>
                          {r.source}
                          {r.is_simulated ? ' (SIM)' : ''}
                        </td>
                        <td>{r.observation_date ?? '-'}</td>
                        <td>
                          {r.zones_updated}/{r.zones_expected}
                        </td>
                        <td>{r.fallback_used ? 'Yes' : 'No'}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="card">
            <h2>Recent Alert Events</h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Title</th>
                    <th>Channel</th>
                    <th>Status</th>
                    <th>Test?</th>
                  </tr>
                </thead>
                <tbody>
                  {alerts.length === 0 ? (
                    <tr>
                      <td colSpan={5}>No alert events yet.</td>
                    </tr>
                  ) : (
                    alerts.map((a) => (
                      <tr key={a.id}>
                        <td>{new Date(a.created_at).toLocaleString()}</td>
                        <td>{a.title}</td>
                        <td>{a.channel}</td>
                        <td>{a.status}</td>
                        <td>{a.is_test ? 'Yes' : 'No'}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </main>
      )}
    </div>
  );
}
