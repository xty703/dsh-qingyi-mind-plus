import { useCallback, useEffect, useRef, useState } from 'react'
import { Loader2, MessageSquareText, Search, X } from 'lucide-react'
import { api } from '../api'
import { CopyButton } from '../components/CopyButton'
import type { DataMode, EventItem } from '../types'
import { formatDateTime, formatNumber, formatRelativeTime } from '../utils'

interface EventsViewProps {
  mode: DataMode
  initialQuery?: string
}

const PAGE_SIZE = 50

function roleMeta(item: EventItem): { label: string; isAssistant: boolean } {
  const isAssistant = item.role === 'assistant'
  const rawSpeaker = (item.speaker || '').trim()
  const lower = rawSpeaker.toLowerCase()
  const isGeneric =
    !rawSpeaker ||
    lower === 'owner' ||
    lower === 'user' ||
    lower === 'human' ||
    lower === 'ali' ||
    lower === 'assistant' ||
    lower === 'ai' ||
    lower === 'bot' ||
    rawSpeaker === '用户' ||
    rawSpeaker === '助手'

  if (isAssistant) {
    return {
      label: isGeneric ? '助手' : `助手 · ${rawSpeaker}`,
      isAssistant: true,
    }
  }
  return {
    label: isGeneric ? '用户' : `用户 · ${rawSpeaker}`,
    isAssistant: false,
  }
}

export function EventsView({ mode, initialQuery = '' }: EventsViewProps) {
  const [query, setQuery] = useState(initialQuery)
  const [debouncedQuery, setDebouncedQuery] = useState(initialQuery.trim())
  const [items, setItems] = useState<EventItem[]>([])
  const [total, setTotal] = useState(0)
  const [hasMore, setHasMore] = useState(false)
  const [loading, setLoading] = useState(true)
  const [loadingMore, setLoadingMore] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const t = window.setTimeout(() => {
      setDebouncedQuery(query.trim())
    }, 200)
    return () => window.clearTimeout(t)
  }, [query])

  useEffect(() => {
    const ac = new AbortController()
    setLoading(true)
    setError(null)

    api
      .events(mode, { q: debouncedQuery, limit: PAGE_SIZE, offset: 0 }, ac.signal)
      .then((res) => {
        setItems(res.items || [])
        setTotal(res.total || 0)
        setHasMore(Boolean(res.has_more))
        setLoading(false)
      })
      .catch((err) => {
        if (err?.name === 'AbortError') return
        setError(err?.message || '加载失败')
        setLoading(false)
      })

    return () => ac.abort()
  }, [mode, debouncedQuery])

  const handleLoadMore = useCallback(() => {
    if (loadingMore || !hasMore) return
    setLoadingMore(true)
    setError(null)

    api
      .events(mode, { q: debouncedQuery, limit: PAGE_SIZE, offset: items.length })
      .then((res) => {
        const next = res.items || []
        setItems((prev) => {
          const seen = new Set(prev.map((p) => p.id))
          const merged = [...prev]
          for (const item of next) {
            if (!seen.has(item.id)) merged.push(item)
          }
          return merged
        })
        setTotal(res.total || 0)
        setHasMore(Boolean(res.has_more))
        setLoadingMore(false)
      })
      .catch((err) => {
        setError(err?.message || '加载更多失败')
        setLoadingMore(false)
      })
  }, [mode, debouncedQuery, items.length, hasMore, loadingMore])

  const remaining = Math.max(0, total - items.length)

  return (
    <div className="animate-page-enter mx-auto max-w-[820px] px-6 pb-20 pt-8 sm:pt-10">
      {/* 顶部居中标题与搜索框 */}
      <section className="mx-auto max-w-[640px] text-center">
        <h1 className="qy-page-title">已收录对话</h1>
        <p className="mt-1.5 tabular-nums text-[12.5px]" style={{ color: 'var(--text-tertiary)' }}>
          {loading
            ? '正在读取对话记录…'
            : debouncedQuery
              ? `匹配到 ${formatNumber(total)} 条原话`
              : `共收录 ${formatNumber(total)} 条对话 · 按时间倒序`}
        </p>

        <form
          onSubmit={(e) => {
            e.preventDefault()
            setDebouncedQuery(query.trim())
          }}
          className="spotlight-shell mt-5 flex h-11 items-center gap-2.5 px-3.5 text-left"
        >
          <Search
            className="h-4 w-4 shrink-0"
            style={{ color: 'var(--text-tertiary)' }}
            strokeWidth={1.9}
          />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="筛选聊天原话关键词…"
            className="w-full bg-transparent text-[14px] outline-none placeholder:text-[var(--text-tertiary)]"
            style={{ color: 'var(--text-primary)' }}
          />
          {query && (
            <button
              type="button"
              onClick={() => {
                setQuery('')
                setDebouncedQuery('')
                inputRef.current?.focus()
              }}
              className="rounded-md p-1 transition-colors hover:bg-[var(--bg-subtle)]"
              style={{ color: 'var(--text-tertiary)' }}
              aria-label="清空搜索"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </form>
      </section>

      {error && (
        <div
          className="mt-6 rounded-xl border px-4 py-3 text-[13px]"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--tone-danger-border)',
            color: 'var(--tone-danger)',
          }}
        >
          {error}
        </div>
      )}

      {/* 对话记录卡片列表 */}
      <section className="mt-7 space-y-3">
        {loading ? (
          <div className="min-h-[200px]" aria-busy="true" />
        ) : items.length === 0 ? (
          <div className="bento-card flex flex-col items-center justify-center px-6 py-16 text-center">
            <MessageSquareText
              className="h-7 w-7"
              style={{ color: 'var(--text-tertiary)' }}
              strokeWidth={1.5}
            />
            <p className="mt-3 text-[13.5px] font-medium" style={{ color: 'var(--text-secondary)' }}>
              {debouncedQuery ? '没有找到包含该关键词的对话原话' : '暂无已收录的对话记录'}
            </p>
            {debouncedQuery && (
              <button
                type="button"
                onClick={() => {
                  setQuery('')
                  setDebouncedQuery('')
                }}
                className="mt-3 rounded-lg border px-3 py-1.5 text-[12.5px] font-medium transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle)]"
                style={{
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-secondary)',
                }}
              >
                清空筛选条件
              </button>
            )}
          </div>
        ) : (
          items.map((item) => {
            const meta = roleMeta(item)
            return (
              <article key={item.id} className="bento-card px-5 py-4">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span
                      className="inline-flex h-[20px] shrink-0 items-center gap-1.5 rounded-[6px] px-1.5 text-[11px] font-medium leading-none"
                      style={
                        meta.isAssistant
                          ? {
                              backgroundColor: 'var(--accent-soft)',
                              color: 'var(--accent)',
                            }
                          : {
                              backgroundColor: 'var(--bg-subtle)',
                              color: 'var(--text-secondary)',
                            }
                      }
                    >
                      <span
                        className="h-[5px] w-[5px] rounded-full"
                        style={{
                          backgroundColor: meta.isAssistant ? 'var(--accent)' : 'var(--text-secondary)',
                          opacity: meta.isAssistant ? 0.9 : 0.55,
                        }}
                      />
                      {meta.label}
                    </span>
                    <span
                      className="tabular-nums text-[12px]"
                      style={{ color: 'var(--text-tertiary)' }}
                      title={item.id}
                    >
                      {formatDateTime(item.ts)}
                    </span>
                    <span
                      className="hidden text-[12px] sm:inline"
                      style={{ color: 'var(--text-tertiary)' }}
                    >
                      · {formatRelativeTime(item.ts)}
                    </span>
                  </div>

                  <div className="shrink-0">
                    <CopyButton text={item.text} label="复制原话" compact />
                  </div>
                </div>

                <p
                  className="mt-2.5 whitespace-pre-wrap break-words text-[14px] leading-[1.7]"
                  style={{ color: 'var(--text-primary)' }}
                >
                  {item.text}
                </p>
              </article>
            )
          })
        )}
      </section>

      {/* 底部加载更多 */}
      {!loading && items.length > 0 && (
        <div className="mt-6 flex flex-col items-center justify-center gap-2">
          {hasMore ? (
            <button
              type="button"
              disabled={loadingMore}
              onClick={handleLoadMore}
              className="inline-flex items-center gap-2 rounded-xl border px-4 py-2 text-[13px] font-medium transition-colors duration-150 hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-60"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-primary)',
                boxShadow: 'var(--shadow-card)',
              }}
            >
              {loadingMore && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              <span>
                {loadingMore
                  ? '正在加载…'
                  : `加载更多（剩余 ${formatNumber(remaining)} 条）`}
              </span>
            </button>
          ) : (
            <p className="tabular-nums text-[12px]" style={{ color: 'var(--text-tertiary)' }}>
              已展示全部 {formatNumber(items.length)} 条对话
            </p>
          )}
        </div>
      )}
    </div>
  )
}
