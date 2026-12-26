import { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, ArrowRight, GitCommitHorizontal, Search, X } from 'lucide-react'
import { api } from '../api'
import { CustomSelect, type SelectOption } from '../components/CustomSelect'
import { SourceTag } from '../components/SourceTag'
import type { BeliefItem, ConflictPair, DataMode, DraftGroup, RouteState } from '../types'
import { formatDateShort, statusLabel } from '../utils'

type TabKind = 'all' | 'revised' | 'conflicts' | 'drafts'
type StatusFilter = 'active' | 'all' | 'old' | 'inference'

const STATUS_OPTIONS: SelectOption<StatusFilter>[] = [
  { value: 'active', label: '仅看活跃' },
  { value: 'all', label: '全部状态' },
  { value: 'old', label: '历史版本' },
  { value: 'inference', label: '待核推测' },
]

const TABS: Array<{ key: TabKind; label: string }> = [
  { key: 'all', label: '全部' },
  { key: 'revised', label: '已修订' },
  { key: 'conflicts', label: '冲突' },
  { key: 'drafts', label: '待审' },
]

interface BeliefsViewProps {
  mode: DataMode
  initialTab?: TabKind
  initialStatus?: StatusFilter
  initialQuery?: string
  onNavigate: (route: RouteState) => void
}

export function BeliefsView({
  mode,
  initialTab = 'all',
  initialStatus = 'active',
  initialQuery = '',
  onNavigate,
}: BeliefsViewProps) {
  const [tab, setTab] = useState<TabKind>(initialTab)
  const [status, setStatus] = useState<StatusFilter>(initialStatus)
  const [query, setQuery] = useState(initialQuery)
  const [debouncedQuery, setDebouncedQuery] = useState(initialQuery)
  const [page, setPage] = useState(1)

  const [beliefs, setBeliefs] = useState<BeliefItem[]>([])
  const [total, setTotal] = useState(0)
  const [conflicts, setConflicts] = useState<ConflictPair[]>([])
  const [drafts, setDrafts] = useState<DraftGroup[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const pageSize = 24

  useEffect(() => {
    const t = window.setTimeout(() => {
      setDebouncedQuery(query.trim())
      setPage(1)
    }, 180)
    return () => window.clearTimeout(t)
  }, [query])

  useEffect(() => {
    if (tab !== 'all' && tab !== 'revised') return
    const ac = new AbortController()
    setLoading(true)
    setError(null)

    api
      .beliefs(
        mode,
        {
          status,
          q: debouncedQuery,
          page,
          page_size: pageSize,
          revised_only: tab === 'revised',
        },
        ac.signal,
      )
      .then((res) => {
        setBeliefs(res.items || [])
        setTotal(res.total || 0)
        setLoading(false)
      })
      .catch((err) => {
        if (err?.name === 'AbortError') return
        setError(err?.message || '加载失败')
        setLoading(false)
      })

    return () => ac.abort()
  }, [mode, tab, status, debouncedQuery, page])

  useEffect(() => {
    if (tab !== 'conflicts' && tab !== 'drafts') return
    const ac = new AbortController()
    setLoading(true)
    setError(null)

    if (tab === 'conflicts') {
      api
        .conflicts(mode, 1, 50, ac.signal)
        .then((res) => {
          setConflicts(res.items || [])
          setTotal(res.total || 0)
          setLoading(false)
        })
        .catch((err) => {
          if (err?.name === 'AbortError') return
          setError(err?.message || '加载失败')
          setLoading(false)
        })
    } else {
      api
        .drafts(mode, 1, 50, ac.signal)
        .then((res) => {
          setDrafts(res.items || [])
          setTotal(res.total || 0)
          setLoading(false)
        })
        .catch((err) => {
          if (err?.name === 'AbortError') return
          setError(err?.message || '加载失败')
          setLoading(false)
        })
    }

    return () => ac.abort()
  }, [mode, tab])

  const normalizedQuery = query.trim().toLowerCase()

  const filteredConflicts = useMemo(() => {
    if (!normalizedQuery) return conflicts
    return conflicts.filter((pair) => {
      const hay = [
        pair.left.proposition,
        pair.left.id,
        pair.left.subject_qq || '',
        pair.right.proposition,
        pair.right.id,
        pair.right.subject_qq || '',
        pair.rule || '',
      ]
        .join(' ')
        .toLowerCase()
      return hay.includes(normalizedQuery)
    })
  }, [conflicts, normalizedQuery])

  const filteredDrafts = useMemo(() => {
    if (!normalizedQuery) return drafts
    return drafts.filter((grp) => {
      const hay = [
        grp.title,
        ...grp.items.flatMap((it) => [
          it.restatement,
          it.id,
          it.kind,
          it.subject_ref || '',
          ...(it.reasons || []),
        ]),
      ]
        .join(' ')
        .toLowerCase()
      return hay.includes(normalizedQuery)
    })
  }, [drafts, normalizedQuery])

  const isStatusDisabled = tab === 'conflicts' || tab === 'drafts'
  const displayTotal =
    tab === 'conflicts'
      ? filteredConflicts.length
      : tab === 'drafts'
        ? filteredDrafts.length
        : total

  const searchPlaceholder =
    tab === 'conflicts'
      ? '按关键词、规则或编号筛选冲突记忆…'
      : tab === 'drafts'
        ? '按关键词、原因或主题筛选待审记忆…'
        : tab === 'revised'
          ? '按关键词、主题或编号筛选已修订记忆…'
          : '按关键词、主题或编号筛选记忆…'

  const totalPages = Math.max(1, Math.ceil(total / pageSize))

  return (
    <div className="animate-page-enter mx-auto max-w-[1080px] px-6 pb-20 pt-8">
      {/* 页面标题与总数 */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="qy-page-title">
            记忆列表
          </h1>
          <p className="mt-1 tabular-nums text-[12.5px]" style={{ color: 'var(--text-tertiary)' }}>
            {loading ? '正在加载…' : `共 ${displayTotal} 条记录`}
          </p>
        </div>

        {/* 胶囊筛选栏 + 自定义下拉（零原生 select，固定占位不跳动） */}
        <div className="flex flex-wrap items-center gap-2.5">
          <div
            className="inline-flex h-9 items-center rounded-xl p-[3px]"
            style={{
              backgroundColor: 'var(--bg-subtle)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            {TABS.map((t) => {
              const active = tab === t.key
              return (
                <button
                  key={t.key}
                  type="button"
                  onClick={() => {
                    setTab(t.key)
                    setPage(1)
                  }}
                  className="rounded-[9px] px-3 py-1 text-[12.5px] font-medium transition-all duration-150"
                  style={
                    active
                      ? {
                          backgroundColor: 'var(--bg-surface)',
                          color: 'var(--text-primary)',
                          boxShadow: '0 1px 2px rgba(0,0,0,0.08)',
                        }
                      : { color: 'var(--text-secondary)' }
                  }
                >
                  {t.label}
                </button>
              )
            })}
          </div>

          <CustomSelect
            value={status}
            options={STATUS_OPTIONS}
            onChange={(v) => {
              setStatus(v)
              setPage(1)
            }}
            ariaLabel="按状态筛选"
            disabled={isStatusDisabled}
            title={isStatusDisabled ? '当前标签下状态筛选不可用' : undefined}
          />
        </div>
      </div>

      {/* 极简搜索条（全标签统一固定高度与圆角） */}
      <div className="spotlight-shell mt-5 flex h-11 items-center gap-2.5 px-3.5" style={{ borderRadius: '14px' }}>
        <Search className="h-4 w-4 shrink-0" style={{ color: 'var(--text-tertiary)' }} strokeWidth={1.9} />
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={searchPlaceholder}
          className="w-full bg-transparent text-[14px] outline-none placeholder:text-[var(--text-tertiary)]"
          style={{ color: 'var(--text-primary)' }}
        />
        {query && (
          <button
            type="button"
            onClick={() => setQuery('')}
            className="rounded-md p-1 transition-colors hover:bg-[var(--bg-subtle)]"
            style={{ color: 'var(--text-tertiary)' }}
            aria-label="清空搜索"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
      </div>

      {error && (
        <div
          className="mt-5 rounded-2xl border px-4 py-3 text-[13px]"
          style={{ borderColor: 'rgba(239, 68, 68, 0.35)', color: '#ef4444' }}
        >
          {error}
        </div>
      )}

      {/* 内容区 */}
      <div className="mt-5">
        {loading ? (
          <div className="min-h-[160px]" aria-busy="true" />
        ) : tab === 'conflicts' ? (
          filteredConflicts.length === 0 ? (
            <div
              className="bento-card px-6 py-14 text-center text-[13.5px]"
              style={{ borderRadius: '18px', color: 'var(--text-tertiary)' }}
            >
              {normalizedQuery ? '没有找到符合条件的冲突记忆' : '当前没有检测到相互冲突的记忆'}
            </div>
          ) : (
            <div className="space-y-4">
              {filteredConflicts.map((pair, idx) => (
                <div key={`${pair.left.id}-${pair.right.id}-${idx}`} className="bento-card overflow-hidden p-5" style={{ borderRadius: '18px' }}>
                  <div className="mb-3 flex items-center justify-between text-[12px]">
                    <span className="inline-flex items-center gap-1.5 font-medium text-amber-600 dark:text-amber-400">
                      <AlertTriangle className="h-3.5 w-3.5" />
                      潜在冲突 #{idx + 1}
                    </span>
                    <span className="tabular-nums" style={{ color: 'var(--text-tertiary)' }}>
                      {pair.rule ? `规则 ${pair.rule}` : ''}
                      {pair.similarity ? ` · 相似度 ${Math.round(pair.similarity * 100)}%` : ''}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                    {[pair.left, pair.right].map((side, si) => (
                      <button
                        key={side.id}
                        type="button"
                        onClick={() => onNavigate({ view: 'detail', id: side.id, from: 'beliefs' })}
                        className="group rounded-xl border p-4 text-left transition-colors duration-150 hover:border-[var(--border-strong)]"
                        style={{
                          backgroundColor: 'var(--bg-subtle)',
                          borderColor: 'var(--border-subtle)',
                        }}
                      >
                        <div className="flex items-center justify-between text-[11.5px]" style={{ color: 'var(--text-tertiary)' }}>
                          <span>{si === 0 ? '较早记录' : '较新记录'} · {formatDateShort(side.first_ts)}</span>
                          <ArrowRight className="h-3.5 w-3.5 opacity-0 transition-opacity group-hover:opacity-100" />
                        </div>
                        <p className="mt-2 text-[13.5px] leading-relaxed" style={{ color: 'var(--text-primary)' }}>
                          {side.proposition}
                        </p>
                      </button>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )
        ) : tab === 'drafts' ? (
          filteredDrafts.length === 0 ? (
            <div
              className="bento-card px-6 py-14 text-center text-[13.5px]"
              style={{ borderRadius: '18px', color: 'var(--text-tertiary)' }}
            >
              {normalizedQuery ? '没有找到符合条件的待审记忆' : '当前没有待审核的候选记忆'}
            </div>
          ) : (
            <div
              className="bento-card divide-y overflow-hidden"
              style={{ borderRadius: '18px', borderColor: 'var(--border-subtle)' }}
            >
              {filteredDrafts.map((grp, idx) => (
                <div key={idx} className="px-5 py-4" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="flex items-start justify-between gap-4">
                    <p className="text-[14px] font-medium leading-relaxed" style={{ color: 'var(--text-primary)' }}>
                      {grp.title}
                    </p>
                    <span
                      className="shrink-0 rounded-full px-2 py-0.5 tabular-nums text-[11px] font-medium"
                      style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
                    >
                      {grp.items.length} 条候选
                    </span>
                  </div>
                  {grp.items[0]?.reasons && grp.items[0].reasons.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {grp.items[0].reasons.map((r, ri) => (
                        <span
                          key={ri}
                          className="rounded-md px-2 py-0.5 text-[11px]"
                          style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-tertiary)' }}
                        >
                          {r}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )
        ) : beliefs.length === 0 ? (
          <div
            className="bento-card px-6 py-14 text-center text-[13px]"
            style={{ color: 'var(--text-tertiary)' }}
          >
            {tab === 'revised'
              ? normalizedQuery
                ? '没有找到符合条件的已修订记忆'
                : '当前没有已修订的记忆'
              : '没有找到符合条件的记忆'}
          </div>
        ) : (
          <>
            <div className="bento-card overflow-hidden">
              <ul>
                {beliefs.map((item) => {
                  const st = statusLabel(item.status)
                  return (
                    <li key={item.id} className="border-t first:border-t-0" style={{ borderColor: 'var(--border-subtle)' }}>
                      <button
                        type="button"
                        onClick={() => onNavigate({ view: 'detail', id: item.id, from: 'beliefs' })}
                        className="group flex w-full items-start justify-between gap-5 px-5 py-3.5 text-left transition-colors duration-150 hover:bg-[var(--bg-hover)]"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            {!st.active && (
                              <span
                                className="inline-flex h-[20px] items-center rounded-[6px] px-1.5 text-[11px] font-medium leading-none"
                                style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-tertiary)' }}
                              >
                                {st.text}
                              </span>
                            )}
                            <SourceTag source={item.source} />
                            {item.revision_count > 0 && (
                              <span
                                className="inline-flex items-center gap-1 text-[11.5px] tabular-nums"
                                style={{ color: 'var(--text-secondary)' }}
                              >
                                <GitCommitHorizontal className="h-3.5 w-3.5" strokeWidth={1.8} />
                                修订 {item.revision_count}
                              </span>
                            )}
                          </div>
                          <p
                            className="mt-1.5 text-[14px] leading-[1.6]"
                            style={{ color: st.active ? 'var(--text-primary)' : 'var(--text-secondary)' }}
                          >
                            {item.proposition}
                          </p>
                        </div>

                        <div className="mt-0.5 flex shrink-0 items-center gap-2.5">
                          <span
                            className="tabular-nums text-[12px]"
                            style={{ color: 'var(--text-tertiary)' }}
                          >
                            {formatDateShort(item.last_ts)}
                          </span>
                          <ArrowRight
                            className="h-3.5 w-3.5 opacity-0 transition-all duration-150 group-hover:translate-x-0.5 group-hover:opacity-100"
                            style={{ color: 'var(--text-tertiary)' }}
                            strokeWidth={1.9}
                          />
                        </div>
                      </button>
                    </li>
                  )
                })}
              </ul>
            </div>

            {/* 分页器 */}
            {(tab === 'all' || tab === 'revised') && totalPages > 1 && (
              <div className="mt-5 flex items-center justify-between text-[13px]">
                <span className="tabular-nums" style={{ color: 'var(--text-tertiary)' }}>
                  第 {page} / {totalPages} 页
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    className="rounded-xl border px-3 py-1.5 font-medium transition-colors disabled:opacity-40"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  >
                    上一页
                  </button>
                  <button
                    type="button"
                    disabled={page >= totalPages}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                    className="rounded-xl border px-3 py-1.5 font-medium transition-colors disabled:opacity-40"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  >
                    下一页
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}
