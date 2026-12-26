import { useEffect, useRef, useState, type ReactNode } from 'react'
import {
  ArrowRight,
  ArrowUpRight,
  BookMarked,
  CornerDownLeft,
  GitCommitHorizontal,
  ListTodo,
  MessagesSquare,
  Search,
  Waypoints,
} from 'lucide-react'
import { api } from '../api'
import { Sparkline } from '../components/Sparkline'
import { SourceTag } from '../components/SourceTag'
import type { BeliefItem, CommitmentItem, DataMode, OverviewResponse, RouteState } from '../types'
import { formatNumber, formatRelativeTime } from '../utils'

interface HomeViewProps {
  mode: DataMode
  onNavigate: (route: RouteState) => void
}

/** Bento 卡片外壳：图标砖 + 标题 + 右上角箭头，数字与脚注由 children 决定 */
function StatCard({
  icon,
  label,
  badge,
  onClick,
  children,
}: {
  icon: ReactNode
  label: string
  badge?: ReactNode
  onClick: () => void
  children: ReactNode
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="bento-card bento-card-interactive group flex min-h-[164px] flex-col p-[18px] text-left"
    >
      <div className="flex items-center justify-between">
        <div className="flex min-w-0 items-center gap-2.5">
          <span className="qy-icon-tile">{icon}</span>
          <span className="truncate text-[13px] font-medium" style={{ color: 'var(--text-secondary)' }}>
            {label}
          </span>
          {badge}
        </div>
        <ArrowUpRight
          className="h-[15px] w-[15px] shrink-0 opacity-0 transition-all duration-200 group-hover:-translate-y-px group-hover:translate-x-px group-hover:opacity-100"
          style={{ color: 'var(--text-tertiary)' }}
          strokeWidth={1.8}
        />
      </div>
      {children}
    </button>
  )
}

function StatNumber({ value, unit, loading }: { value: string; unit: string; loading: boolean }) {
  return (
    <div className="mt-auto flex items-baseline gap-1.5 pt-5">
      <span
        className="qy-num text-[34px] font-normal leading-none"
        style={{ color: loading ? 'var(--text-tertiary)' : 'var(--text-primary)' }}
      >
        {loading ? '—' : value}
      </span>
      {!loading && (
        <span className="text-[12px]" style={{ color: 'var(--text-tertiary)' }}>
          {unit}
        </span>
      )}
    </div>
  )
}

function StatFoot({ children }: { children: ReactNode }) {
  return (
    <div className="mt-2.5 truncate text-[12px] leading-[18px] tabular-nums" style={{ color: 'var(--text-tertiary)' }}>
      {children}
    </div>
  )
}

export function HomeView({ mode, onNavigate }: HomeViewProps) {
  const [overview, setOverview] = useState<OverviewResponse | null>(null)
  const [recentBeliefs, setRecentBeliefs] = useState<BeliefItem[]>([])
  const [topCommitment, setTopCommitment] = useState<CommitmentItem | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const ac = new AbortController()
    setLoading(true)
    setError(null)

    Promise.all([
      api.overview(mode, ac.signal),
      api.beliefs(mode, { status: 'active', page: 1, page_size: 5 }, ac.signal),
      api.commitments(mode, ac.signal),
    ])
      .then(([ov, bel, cmt]) => {
        setOverview(ov)
        setRecentBeliefs(bel.items || [])
        setTopCommitment(cmt.in_progress?.[0] || null)
        setLoading(false)
      })
      .catch((err) => {
        if (err?.name === 'AbortError') return
        setError(err?.message || '加载失败')
        setLoading(false)
      })

    return () => ac.abort()
  }, [mode])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.key === '/' &&
        document.activeElement?.tagName !== 'INPUT' &&
        document.activeElement?.tagName !== 'TEXTAREA'
      ) {
        e.preventDefault()
        inputRef.current?.focus()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const submitSearch = (text?: string) => {
    const q = (text ?? query).trim()
    onNavigate({ view: 'recall', q })
  }

  const kpi = overview?.kpi
  const activeTodos = (kpi?.open_commitments ?? 0) + (kpi?.active_goals ?? 0)
  const vectorTotal = (kpi?.vector_beliefs ?? 0) + (kpi?.vector_windows ?? 0)
  const quickHints = mode === 'demo' ? ['热燕麦拿铁', '团子', '静音茶轴'] : ['咖啡', '习惯', '约定']

  return (
    <div className="animate-page-enter mx-auto max-w-[1080px] px-6 pb-24 pt-12 sm:pt-[72px]">
      {/* Hero + Spotlight 居中搜索框 */}
      <section className="mx-auto max-w-[640px] text-center">
        <div className="qy-eyebrow">Local Memory · 本地长期记忆</div>
        <h1
          className="mt-3 text-[28px] font-light leading-[1.25] tracking-[0.04em] sm:text-[30px]"
          style={{ color: 'var(--text-primary)', fontFamily: 'var(--font-display)' }}
        >
          记得的，都在这里
        </h1>

        <form
          onSubmit={(e) => {
            e.preventDefault()
            submitSearch()
          }}
          className="spotlight-shell mt-8 flex h-[52px] items-center gap-3 pl-[18px] pr-2.5"
        >
          <Search
            className="h-[17px] w-[17px] shrink-0"
            style={{ color: 'var(--text-tertiary)' }}
            strokeWidth={1.9}
          />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="检索长期记忆与对话原话…"
            className="w-full bg-transparent text-[15px] outline-none placeholder:text-[var(--text-tertiary)]"
            style={{ color: 'var(--text-primary)' }}
          />
          {!query && <span className="qy-kbd hidden sm:inline-flex">/</span>}
          <button
            type="submit"
            className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-[9px] px-3 text-[12.5px] font-medium transition-all duration-150 hover:brightness-110 active:scale-[0.97]"
            style={{
              backgroundColor: query ? 'var(--accent)' : 'var(--bg-subtle)',
              color: query ? 'var(--bg-surface)' : 'var(--text-secondary)',
            }}
          >
            <span>检索</span>
            <CornerDownLeft className="h-3 w-3" strokeWidth={2} />
          </button>
        </form>

        <div className="mt-4 flex flex-wrap items-center justify-center gap-1.5 text-[12px]">
          <span className="mr-1" style={{ color: 'var(--text-tertiary)' }}>
            试试
          </span>
          {quickHints.map((hint) => (
            <button
              key={hint}
              type="button"
              onClick={() => submitSearch(hint)}
              className="rounded-[7px] px-2 py-[3px] transition-colors duration-150 hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
              style={{ color: 'var(--text-secondary)' }}
            >
              {hint}
            </button>
          ))}
        </div>
      </section>

      {error && (
        <div
          className="mt-8 rounded-xl border px-4 py-3 text-[13px]"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--tone-danger-border)',
            color: 'var(--tone-danger)',
          }}
        >
          {error}
        </div>
      )}

      {/* 中部 4 张 Bento 卡片 */}
      <section className="mt-14 grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          icon={<BookMarked className="h-[14px] w-[14px]" strokeWidth={1.9} />}
          label="活跃记忆"
          onClick={() => onNavigate({ view: 'beliefs', tab: 'all', status: 'active' })}
        >
          <StatNumber value={formatNumber(kpi?.active_beliefs)} unit="条" loading={loading} />
          <StatFoot>
            {kpi && kpi.superseded_beliefs > 0
              ? `另有 ${formatNumber(kpi.superseded_beliefs)} 条历史版本`
              : '当前生效的长期事实'}
          </StatFoot>
        </StatCard>

        <StatCard
          icon={<ListTodo className="h-[14px] w-[14px]" strokeWidth={1.9} />}
          label="进行中待办"
          onClick={() => onNavigate({ view: 'commitments' })}
        >
          <StatNumber value={formatNumber(activeTodos)} unit="项" loading={loading} />
          <StatFoot>{topCommitment ? topCommitment.text : '当前暂无待办事项'}</StatFoot>
        </StatCard>

        <StatCard
          icon={<MessagesSquare className="h-[14px] w-[14px]" strokeWidth={1.9} />}
          label="已收录对话"
          onClick={() => onNavigate({ view: 'events' })}
        >
          <StatNumber value={formatNumber(kpi?.events_count)} unit="轮" loading={loading} />
          <div className="mt-2 flex items-end gap-2.5">
            <div className="flex-1" style={{ color: 'var(--accent)' }}>
              <Sparkline data={overview?.daily_trend || []} height={22} />
            </div>
            <span className="shrink-0 text-[11px] leading-none" style={{ color: 'var(--text-tertiary)' }}>
              近 30 天
            </span>
          </div>
        </StatCard>

        <StatCard
          icon={<Waypoints className="h-[14px] w-[14px]" strokeWidth={1.9} />}
          label="向量索引"
          badge={
            kpi?.vector_ready ? (
              <span
                className="inline-flex items-center gap-1.5 text-[11px] font-medium"
                style={{ color: 'var(--tone-ok)' }}
              >
                <span className="relative flex h-1.5 w-1.5">
                  <span
                    className="pulse-ring absolute inline-flex h-full w-full rounded-full opacity-70"
                    style={{ backgroundColor: 'var(--tone-ok)' }}
                  />
                  <span className="relative inline-flex h-1.5 w-1.5 rounded-full" style={{ backgroundColor: 'var(--tone-ok)' }} />
                </span>
                在线
              </span>
            ) : (
              <span className="text-[11px] font-medium" style={{ color: 'var(--text-tertiary)' }}>
                未就绪
              </span>
            )
          }
          onClick={() => onNavigate({ view: 'recall', q: '' })}
        >
          <StatNumber value={formatNumber(vectorTotal)} unit="向量" loading={loading} />
          <StatFoot>
            {kpi?.vector_dim
              ? `${kpi.vector_dim} 维 · ${formatNumber(kpi.vector_beliefs)} 记忆 / ${formatNumber(kpi.vector_windows)} 片段`
              : '进入实时语义检索'}
          </StatFoot>
        </StatCard>
      </section>

      {/* 底部「最近沉淀」 */}
      <section className="mt-12">
        <div className="mb-3 flex items-baseline justify-between px-0.5">
          <h2 className="text-[13px] font-semibold tracking-[0.02em]" style={{ color: 'var(--text-primary)' }}>
            最近沉淀
          </h2>
          <span className="text-[12px]" style={{ color: 'var(--text-tertiary)' }}>
            最新 5 条
          </span>
        </div>

        <div className="bento-card overflow-hidden">
          {loading ? (
            <div>
              {[0, 1, 2, 3, 4].map((i) => (
                <div
                  key={i}
                  className="flex items-center justify-between border-t px-5 py-[15px] first:border-t-0"
                  style={{ borderColor: 'var(--border-subtle)' }}
                >
                  <div className="h-3.5 w-2/3 animate-pulse rounded" style={{ backgroundColor: 'var(--bg-subtle)' }} />
                  <div className="h-3 w-14 animate-pulse rounded" style={{ backgroundColor: 'var(--bg-subtle)' }} />
                </div>
              ))}
            </div>
          ) : recentBeliefs.length === 0 ? (
            <div className="px-5 py-14 text-center text-[13px]" style={{ color: 'var(--text-tertiary)' }}>
              暂无记忆记录
            </div>
          ) : (
            <ul>
              {recentBeliefs.map((item) => (
                <li key={item.id} className="border-t first:border-t-0" style={{ borderColor: 'var(--border-subtle)' }}>
                  <button
                    type="button"
                    onClick={() => onNavigate({ view: 'detail', id: item.id, from: 'home' })}
                    className="group flex w-full items-center justify-between gap-5 px-5 py-[13px] text-left transition-colors duration-150 hover:bg-[var(--bg-hover)]"
                  >
                    <div className="flex min-w-0 flex-1 items-center gap-3">
                      <SourceTag source={item.source} />
                      <p className="truncate text-[13.5px] leading-[22px]" style={{ color: 'var(--text-primary)' }}>
                        {item.proposition}
                      </p>
                    </div>

                    <div className="flex shrink-0 items-center gap-3">
                      {item.revision_count > 0 && (
                        <span
                          className="inline-flex items-center gap-1 text-[11.5px] tabular-nums"
                          style={{ color: 'var(--text-secondary)' }}
                        >
                          <GitCommitHorizontal className="h-3.5 w-3.5" strokeWidth={1.8} />
                          修订 {item.revision_count}
                        </span>
                      )}
                      <span
                        className="hidden w-[64px] text-right tabular-nums text-[12px] sm:inline"
                        style={{ color: 'var(--text-tertiary)' }}
                      >
                        {formatRelativeTime(item.last_ts)}
                      </span>
                      <ArrowRight
                        className="-ml-1 h-3.5 w-3.5 opacity-0 transition-all duration-150 group-hover:translate-x-0.5 group-hover:opacity-100"
                        style={{ color: 'var(--text-tertiary)' }}
                        strokeWidth={1.9}
                      />
                    </div>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      </section>
    </div>
  )
}
