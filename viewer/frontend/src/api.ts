import type {
  BeliefsResponse,
  CommitmentsResponse,
  ConflictsResponse,
  DataMode,
  DetailResponse,
  DraftsResponse,
  EventsResponse,
  MetaResponse,
  OverviewResponse,
  RecallResponse,
} from './types'

async function fetchJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal, cache: 'no-store' })
  if (!res.ok) {
    let msg = `请求失败 (${res.status})`
    try {
      const err = await res.json()
      if (err?.error) msg = err.error
    } catch {
      // ignore json parse error
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export const api = {
  meta(signal?: AbortSignal) {
    return fetchJson<MetaResponse>('/api/meta', signal)
  },
  overview(mode: DataMode, signal?: AbortSignal) {
    return fetchJson<OverviewResponse>(`/api/overview?mode=${mode}`, signal)
  },
  beliefs(
    mode: DataMode,
    opts: { status?: string; q?: string; page?: number; page_size?: number; revised_only?: boolean } = {},
    signal?: AbortSignal,
  ) {
    const params = new URLSearchParams({ mode })
    if (opts.status) params.set('status', opts.status)
    if (opts.q) params.set('q', opts.q)
    if (opts.revised_only) params.set('revised_only', '1')
    if (opts.page) params.set('page', String(opts.page))
    if (opts.page_size) params.set('page_size', String(opts.page_size))
    return fetchJson<BeliefsResponse>(`/api/beliefs?${params.toString()}`, signal)
  },
  detail(mode: DataMode, id: string, signal?: AbortSignal) {
    const params = new URLSearchParams({ mode, id })
    return fetchJson<DetailResponse>(`/api/detail?${params.toString()}`, signal)
  },
  commitments(mode: DataMode, signal?: AbortSignal) {
    return fetchJson<CommitmentsResponse>(`/api/commitments?mode=${mode}`, signal)
  },
  conflicts(mode: DataMode, page = 1, pageSize = 30, signal?: AbortSignal) {
    return fetchJson<ConflictsResponse>(
      `/api/conflicts?mode=${mode}&page=${page}&page_size=${pageSize}`,
      signal,
    )
  },
  drafts(mode: DataMode, page = 1, pageSize = 30, signal?: AbortSignal) {
    return fetchJson<DraftsResponse>(
      `/api/drafts?mode=${mode}&page=${page}&page_size=${pageSize}`,
      signal,
    )
  },
  recall(mode: DataMode, q: string, budget = 6, signal?: AbortSignal) {
    const params = new URLSearchParams({ mode, q, budget: String(budget) })
    return fetchJson<RecallResponse>(`/api/recall?${params.toString()}`, signal)
  },
  events(
    mode: DataMode,
    opts: { q?: string; limit?: number; offset?: number } = {},
    signal?: AbortSignal,
  ) {
    const params = new URLSearchParams({ mode })
    if (opts.q) params.set('q', opts.q)
    if (opts.limit !== undefined) params.set('limit', String(opts.limit))
    if (opts.offset !== undefined) params.set('offset', String(opts.offset))
    return fetchJson<EventsResponse>(`/api/events?${params.toString()}`, signal)
  },
}
