import type {
  LevelName,
  MetaResponse,
  ScenarioPreset,
  SuscClass,
  SuscMode,
  ZoneFeature,
  ZoneLiveStatus,
} from './types';

export const LEVEL_COLORS: Record<LevelName, string> = {
  NORMAL: '#2e7d32',
  WATCH: '#d99100',
  WARNING: '#e65100',
  HIGH: '#c62828',
};

export const SUSC_COLORS: Record<SuscClass, string> = {
  LOW: '#3f7d58',
  MODERATE: '#d99100',
  HIGH: '#c62828',
};

const MATRIX: Record<string, LevelName> = {
  'NORMAL x LOW': 'NORMAL',
  'NORMAL x MODERATE': 'NORMAL',
  'NORMAL x HIGH': 'WATCH',
  'WATCH x LOW': 'WATCH',
  'WATCH x MODERATE': 'WATCH',
  'WATCH x HIGH': 'WARNING',
  'WARNING x LOW': 'WARNING',
  'WARNING x MODERATE': 'WARNING',
  'WARNING x HIGH': 'HIGH',
  'HIGH x LOW': 'HIGH',
  'HIGH x MODERATE': 'HIGH',
  'HIGH x HIGH': 'HIGH',
};

export function valueAt(pts: number[], vals: number[], p: number): number {
  if (p <= pts[0]) return vals[0];
  if (p >= pts[pts.length - 1]) return vals[vals.length - 1];
  for (let i = 0; i < pts.length - 1; i++) {
    if (p >= pts[i] && p <= pts[i + 1]) {
      const denom = pts[i + 1] - pts[i];
      const t = denom > 0 ? (p - pts[i]) / denom : 0;
      return vals[i] + t * (vals[i + 1] - vals[i]);
    }
  }
  return vals[vals.length - 1];
}

export function positionOf(value: number | null, pts: number[], vals: number[]): number | null {
  if (value == null || !Number.isFinite(value)) return null;
  if (value <= vals[0]) return pts[0];
  if (value >= vals[vals.length - 1]) return pts[pts.length - 1];
  for (let i = 0; i < vals.length - 1; i++) {
    if (value >= vals[i] && value <= vals[i + 1]) {
      const denom = vals[i + 1] - vals[i];
      const frac = denom > 0 ? (value - vals[i]) / denom : 0;
      return pts[i] + frac * (pts[i + 1] - pts[i]);
    }
  }
  return 50;
}

export function severityFor(pctl: number | null): LevelName {
  if (pctl == null) return 'NORMAL';
  if (pctl >= 95) return 'HIGH';
  if (pctl >= 90) return 'WARNING';
  if (pctl >= 75) return 'WATCH';
  return 'NORMAL';
}

export function priorityFor(sev: LevelName, susc: SuscClass): LevelName {
  return MATRIX[`${sev} x ${susc}`] ?? sev;
}

export function pickSusc(feat: ZoneFeature, suscMode: SuscMode): { cls: SuscClass; label: string } {
  const p = feat.properties;
  if (suscMode === 'baseline' && p.baseline_susc_class) {
    return { cls: p.baseline_susc_class, label: 'Legacy terrain index' };
  }
  if (p.ml_susc_class) {
    return { cls: p.ml_susc_class, label: 'Spatial-CV Random Forest' };
  }
  return { cls: p.susc_class, label: p.susc_source === 'spatial_cv_rf' ? 'Spatial-CV Random Forest' : 'Legacy terrain index' };
}

export function scoreFromInputs(
  feat: ZoneFeature,
  meta: MetaResponse | null,
  suscMode: SuscMode,
  preset: ScenarioPreset,
  customR24: number,
  customR72: number,
  biasAdjustedRatio: number | null,
  liveOverride?: ZoneLiveStatus | null,
) {
  const p = feat.properties;
  const { cls: susc_class, label: susc_label } = pickSusc(feat, suscMode);

  let r24_mm: number | null = null;
  let r72_mm: number | null = null;
  let r24_forecast_mm: number | null = null;

  if (liveOverride) {
    const scale = biasAdjustedRatio && biasAdjustedRatio > 0 ? 1 / biasAdjustedRatio : 1;
    r24_mm = liveOverride.r24_mm * scale;
    r72_mm = liveOverride.r72_mm * scale;
    r24_forecast_mm = liveOverride.r24_forecast_mm;
  } else if (preset !== 'CUSTOM') {
    const q = (meta?.presets?.[preset] ?? 0.5) * 100;
    r24_mm = valueAt(p.cdf_pts, p.r24_cdf, q);
    r72_mm = valueAt(p.cdf_pts, p.r72_cdf, q);
  } else {
    r24_mm = customR24;
    r72_mm = customR72;
  }

  const pctl_r24 = positionOf(r24_mm, p.cdf_pts, p.r24_cdf);
  const pctl_r72 = positionOf(r72_mm, p.cdf_pts, p.r72_cdf);
  const valid = [pctl_r24, pctl_r72].filter((x): x is number => x != null);
  const pctl_effective = valid.length ? Math.max(...valid) : null;
  const severity = severityFor(pctl_effective);
  const priority = priorityFor(severity, susc_class);

  return {
    zone_id: p.zone_id,
    r24_mm,
    r72_mm,
    r24_forecast_mm,
    pctl_r24,
    pctl_r72,
    pctl_effective,
    severity,
    susc_class,
    susc_label,
    priority,
  };
}
