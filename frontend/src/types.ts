export type LevelName = 'NORMAL' | 'WATCH' | 'WARNING' | 'HIGH';
export type SuscClass = 'LOW' | 'MODERATE' | 'HIGH';
export type AppMode = 'live' | 'scenario';
export type SuscMode = 'active' | 'baseline';
export type ScenarioPreset = 'NORMAL' | 'HEAVY' | 'VERY_HEAVY' | 'EXTREME' | 'CUSTOM';

export interface ZoneLiveStatus {
  observation_date: string;
  source: string;
  is_simulated: boolean;
  r24_mm: number;
  r72_mm: number;
  r24_forecast_mm: number | null;
  pctl_r24: number;
  pctl_r72: number;
  pctl_effective: number;
  rainfall_severity: LevelName;
  susc_source: string;
  susc_class: SuscClass;
  priority: LevelName;
  season_status: string;
  updated_at?: string | null;
}

export interface ZoneProps {
  zone_id: string;
  area_km2: number;
  n_cells: number;
  centroid_lon: number;
  centroid_lat: number;
  dem_elev_m: number;
  dem_slope_deg: number;
  dem_tri: number;
  rain_mean: number;
  rain_cv: number;
  geology_class: string;
  susc_score: number;
  susc_class: SuscClass;
  susc_source?: string;
  baseline_susc_score?: number;
  baseline_susc_class?: SuscClass;
  ml_susc_score?: number | null;
  ml_susc_class?: SuscClass | null;
  r24_p50: number;
  r24_p75: number;
  r24_p90: number;
  r24_p95: number;
  r24_p99: number;
  r72_p50: number;
  r72_p75: number;
  r72_p90: number;
  r72_p95: number;
  r24_cdf: number[];
  r72_cdf: number[];
  cdf_pts: number[];
  live?: ZoneLiveStatus | null;
}

export interface ZoneFeature {
  type: 'Feature';
  geometry: GeoJSON.Geometry;
  properties: ZoneProps;
}

export interface ZonesCollection {
  type: 'FeatureCollection';
  features: ZoneFeature[];
}

export interface SeasonStatus {
  date: string;
  in_monsoon: boolean;
  status: 'monsoon' | 'off_season';
  baseline_months: string;
  notice: string;
}

export interface LatestStatusResponse {
  has_live_data: boolean;
  source: string | null;
  is_simulated: boolean;
  observation_date: string | null;
  last_good_run_at: string | null;
  last_attempt_at: string | null;
  last_attempt_status: string | null;
  fallback_used: boolean;
  stale: boolean;
  season_status: SeasonStatus;
  priority_counts: Record<LevelName, number>;
  severity_counts: Record<LevelName, number>;
  affected_zones: number;
  source_note: string;
  zones: Record<string, ZoneLiveStatus>;
}

export interface RunSummary {
  id: number;
  started_at: string;
  finished_at: string | null;
  status: string;
  source: string;
  is_simulated: boolean;
  observation_date: string | null;
  zones_expected: number;
  zones_updated: number;
  fallback_used: boolean;
  error_message: string | null;
  duration_ms: number | null;
}

export interface AlertEvent {
  id: number;
  created_at: string;
  kind: string;
  channel: string;
  status: string;
  title: string;
  message: string;
  affected_zones: number;
  is_test: boolean;
  response_code: number | null;
  error_message: string | null;
}

export interface BiasOverall {
  imerg_mean_mm_day: number;
  open_meteo_mean_mm_day: number;
  mean_bias_mm_day: number;
  rmse_mm_day: number;
  ratio_open_meteo_to_imerg: number;
  pearson_r: number;
  imerg_p90_mm: number;
  open_meteo_p90_mm: number;
  imerg_p95_mm: number;
  open_meteo_p95_mm: number;
}

export interface MlModelResult {
  model: string;
  spatial_cv_roc_auc: number;
  spatial_cv_roc_auc_mean_fold: number;
  spatial_cv_roc_auc_std_fold: number;
  fold_aucs: number[];
  spatial_cv_pr_auc: number;
  brier_score: number;
  calibration_bins: { mean_predicted: number; observed_rate: number }[];
}

export interface MetaResponse {
  severity_bands: Record<string, { min_pctl: number; max_pctl: number; color: string }>;
  severity_order: LevelName[];
  priority_matrix: Record<string, LevelName>;
  priority_order: LevelName[];
  presets: Record<string, number>;
  rain_years: number[];
  n_days: number;
  disclaimer: string;
  source_mismatch_note: string;
  season_status: SeasonStatus;
  ml_metrics?: {
    model_version: string;
    selected_model: string;
    features_count: number;
    baseline_comparison: {
      name: string;
      roc_auc: number;
      pr_auc: number;
      class_counts: Record<string, number>;
    };
    models_spatial_cv: MlModelResult[];
    new_class_counts: Record<string, number>;
    top_features: { feature: string; importance?: number; abs_coef?: number }[];
    honesty_note: string;
    data_summary: {
      n_positive_zones: number;
      n_negative_zones: number;
      positive_rate: number;
      total_events_joined: number;
    };
  } | null;
  bias_report?: {
    window: string;
    sample_zones: number;
    total_zone_days: number;
    overall: BiasOverall;
    interpretation: string;
  } | null;
  dated_events_audit?: {
    arunachal_pradesh: {
      distinct_valid_dates: number;
      unique_slides_with_date: number;
      dates: string[];
    };
    northeast_india: {
      distinct_valid_dates: number;
      unique_slides_with_date: number;
    };
    threshold_feasibility: {
      can_fit_arunachal_zone_thresholds: boolean;
      verdict: string;
    };
  } | null;
}

export interface ComputedZoneResult {
  zone_id: string;
  r24_mm: number | null;
  r72_mm: number | null;
  r24_forecast_mm: number | null;
  pctl_r24: number | null;
  pctl_r72: number | null;
  pctl_effective: number | null;
  severity: LevelName;
  susc_class: SuscClass;
  susc_label: string;
  priority: LevelName;
}
