export type DataMode = 'demo' | 'live'

export type RouteState =
  | { view: 'home' }
  | { view: 'beliefs'; tab?: 'all' | 'revised' | 'conflicts' | 'drafts'; status?: 'active' | 'all' | 'old' | 'inference'; q?: string }
  | { view: 'detail'; id: string; from?: 'home' | 'beliefs' | 'recall'; fromQuery?: string }
  | { view: 'commitments' }
  | { view: 'recall'; q?: string }
  | { view: 'events'; q?: string }

export interface MetaResponse {
  default_mode: DataMode
  live_available: boolean
  scope: string
  readonly: boolean
}

export interface TrendPoint {
  date: string
  full_date?: string
  events: number
  beliefs: number
  revisions: number
}

export interface OverviewResponse {
  mode: DataMode
  scope: string
  db_label: string
  live_available?: boolean
  kpi: {
    active_beliefs: number
    superseded_beliefs: number
    revisions: number
    open_commitments: number
    active_goals: number
    done_tasks: number
    events_count: number
    vector_beliefs: number
    vector_windows: number
    vector_dim: number
    vector_ready: boolean
  }
  daily_trend: TrendPoint[]
}

export interface BeliefItem {
  id: string
  proposition: string
  subject_qq?: string | null
  source: string
  confidence: number
  status: string
  first_ts: number
  last_ts: number
  root_event_id?: string | null
  revision_count: number
  tags?: string[]
}

export interface BeliefsResponse {
  items: BeliefItem[]
  total: number
  page: number
}

export interface ClaimSpan {
  event_id: string
  quote: string
  span_start?: number
  span_end?: number
  match_kind?: string
  ts: number
  relation: string
  source?: string
  speaker?: string | null
}

export interface BeliefRevision {
  id: string
  old_text: string
  new_text: string
  reason?: string
  ts: number
}

export interface DetailResponse {
  belief: BeliefItem
  claim_span: ClaimSpan[]
  belief_revision: BeliefRevision[]
}

export interface CommitmentItem {
  kind: 'commitment' | 'goal' | string
  id: string
  text: string
  status: string
  due_ts?: number | null
  created: number
}

export interface CommitmentsResponse {
  in_progress: CommitmentItem[]
  completed: CommitmentItem[]
  archived: CommitmentItem[]
  counts: {
    in_progress: number
    completed: number
    archived: number
    total: number
  }
}

export interface ConflictPair {
  left: BeliefItem
  right: BeliefItem
  rule?: string
  similarity?: number
}

export interface ConflictsResponse {
  items: ConflictPair[]
  total: number
  page: number
}

export interface DraftCandidate {
  id: string
  restatement: string
  kind: string
  subject_ref?: string | null
  decision?: string | null
  reasons?: string[]
  evidence?: Array<{ event_id?: string; quote?: string }>
  created: number
}

export interface DraftGroup {
  title: string
  items: DraftCandidate[]
}

export interface DraftsResponse {
  items: DraftGroup[]
  total: number
  page: number
}

export interface RecallBelief {
  id: string
  proposition: string
  source: string
  score: number
  last_ts: number
  revision_count: number
}

export interface RecallQuote {
  event_id: string
  belief_id: string
  quote: string
  speaker: string
  relation: string
  ts: number
}

export interface RecallResponse {
  mode: DataMode
  query: string
  elapsed_ms: number
  matched_beliefs: RecallBelief[]
  matched_quotes: RecallQuote[]
  injected_snippet: string
}

export interface EventItem {
  id: string
  role: 'user' | 'assistant' | string
  speaker?: string | null
  ts: number
  text: string
  source?: string | null
  kind?: string | null
}

export interface EventsResponse {
  mode: DataMode
  items: EventItem[]
  total: number
  limit: number
  offset: number
  has_more: boolean
}
