import type {
  AlertEvent,
  LatestStatusResponse,
  MetaResponse,
  RunSummary,
  ZonesCollection,
} from './types';

export const API_BASE: string = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/+$/, '') || '';

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export async function fetchJsonWithRetry<T>(
  path: string,
  options?: RequestInit & { retries?: number; onWaking?: () => void },
): Promise<T> {
  const url = `${API_BASE}${path}`;
  const retries = options?.retries ?? 3;
  const wakeTimer = setTimeout(() => options?.onWaking?.(), 2200);

  let lastError: Error | null = null;
  try {
    for (let attempt = 1; attempt <= retries; attempt++) {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 25000);
      try {
        const res = await fetch(url, { ...options, signal: controller.signal });
        clearTimeout(timeout);
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} from ${path}`);
        }
        return (await res.json()) as T;
      } catch (err) {
        clearTimeout(timeout);
        lastError = err instanceof Error ? err : new Error(String(err));
        if (attempt < retries) {
          await sleep(1500 * attempt);
        }
      }
    }
  } finally {
    clearTimeout(wakeTimer);
  }
  throw lastError ?? new Error(`Failed to fetch ${path}`);
}

export const api = {
  getMeta: (onWaking?: () => void) => fetchJsonWithRetry<MetaResponse>('/api/meta', { onWaking }),
  getZones: (onWaking?: () => void) => fetchJsonWithRetry<ZonesCollection>('/api/zones', { onWaking }),
  getLatestStatus: () => fetchJsonWithRetry<LatestStatusResponse>('/api/status/latest', { retries: 2 }),
  getRuns: () => fetchJsonWithRetry<RunSummary[]>('/api/runs?limit=10', { retries: 2 }),
  getAlerts: () => fetchJsonWithRetry<AlertEvent[]>('/api/alerts/recent?limit=8', { retries: 2 }),
  lookupZone: (lat: number, lon: number) =>
    fetchJsonWithRetry<{ zone_id: string; lookup_method: string }>(
      `/api/zones/lookup?lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}`,
      { retries: 1 },
    ),
  sendTestAlert: (title: string, message: string, apiKey?: string) =>
    fetchJsonWithRetry<AlertEvent>('/api/alerts/test', {
      method: 'POST',
      retries: 1,
      headers: {
        'Content-Type': 'application/json',
        ...(apiKey ? { 'X-API-Key': apiKey } : {}),
      },
      body: JSON.stringify({ title, message }),
    }),
  // Explicit user-triggered offline fallback (reads static bundle bundled in /data/)
  getOfflineSnapshot: async (): Promise<{ zones: ZonesCollection; meta: MetaResponse }> => {
    const [zRes, mRes] = await Promise.all([
      fetch('/data/scenario_zones.geojson'),
      fetch('/data/scenario_meta.json'),
    ]);
    if (!zRes.ok || !mRes.ok) throw new Error('Offline snapshot files not found.');
    const zones = (await zRes.json()) as ZonesCollection;
    const rawMeta = (await mRes.json()) as MetaResponse;
    const now = new Date();
    const month = now.getUTCMonth() + 1;
    const inMonsoon = month >= 6 && month <= 9;
    return {
      zones,
      meta: {
        ...rawMeta,
        disclaimer:
          rawMeta.disclaimer ||
          'Research prototype — NOT an official warning service. Offline snapshot mode.',
        source_mismatch_note:
          rawMeta.source_mismatch_note ||
          'Offline snapshot uses NASA IMERG-Daily (2018–2022 Jun–Sep) percentiles only.',
        season_status: rawMeta.season_status || {
          date: now.toISOString().slice(0, 10),
          in_monsoon: inMonsoon,
          status: inMonsoon ? 'monsoon' : 'off_season',
          baseline_months: 'June–September (2018–2022)',
          notice: inMonsoon
            ? 'Inside monsoon season.'
            : 'Off-season notice: historical baselines only cover June–September (2018–2022).',
        },
      },
    };
  },
};
