import { useEffect, useRef, useState } from 'react'
import { ArrowRight, ChevronDown, Clock, CornerDownLeft, Search, X } from 'lucide-react'
import { api } from '../api'
import { CopyButton } from '../components/CopyButton'
import { SourceTag } from '../components/SourceTag'
import type { DataMode, RecallResponse, RouteState } from '../types'
import { formatDateTime, formatRelativeTime } from '../utils'

interface RecallViewProps {
  mode: DataMode
  initialQuery?: string
  onNavigate: (route: RouteState) => void
}

export function RecallView({ mode, initialQuery = '', onNavigate }: RecallViewProps) {
  const [input, setInput] = useState(initialQuery)
  const [activeQuery, setActiveQuery] = useState(initialQuery)
  const [result, setResult] = useState<RecallResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [snippetOpen, setSnippetOpen] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    setInput(initialQuery)
    setActiveQuery(initialQuery)
  }, [initialQuery])

  useEffect(() => {
    const q = activeQuery.trim()
    if (!q) {
      setResult(null)
      setLoading(false)
      setError(null)
      inputRef.current?.focus()
      return
    }
    const ac = new AbortController()
    setLoading(true)
    setError(null)
    api
      .recall(mode, q, 6, ac.signal)
      .then((res) => {
        setResult(res)
        setLoading(false)
      })
      .catch((err) => {
        if (err?.name === 'AbortError') return
        setError(err?.message || '检索失败')
        setLoading(false)
      })
    return () => ac.abort()
  }, [mode, activeQuery])

  const quickHints = mode === 'demo' ? ['热燕麦拿铁', '团子', '静音茶轴', '香菜'] : ['咖啡', '习惯', '约定']

  const runSearch = (q?: string) => {
    const target = (q ?? input).trim()
    setInput(target)
    setActiveQuery(target)
  }

  return (
    <div className="animate-page-enter mx-auto max-w-[960px] px-6 pb-20 pt-8">
      {/* Spotlight 大搜索框 */}
      <form
        onSubmit={(e) => {
          e.preventDefault()
          runSearch()
        }}
        className="spotlight-shell flex h-[52px] items-center gap-3 pl-[18px] pr-2.5"
      >
        <Search
          className="h-[17px] w-[17px] shrink-0"
          style={{ color: 'var(--text-tertiary)' }}
          strokeWidth={1.9}
        />
        <input
          ref={inputRef}
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="输入关键词，检索命中事实与按时间正序的原话…"
          className="w-full bg-transparent text-[15px] outline-none placeholder:text-[var(--text-tertiary)]"
          style={{ color: 'var(--text-primary)' }}
        />
        {input && (
          <button
            type="button"
            onClick={() => {
              setInput('')
              setActiveQuery('')
            }}
            className="rounded-md p-1 transition-colors hover:bg-[var(--bg-subtle)]"
            style={{ color: 'var(--text-tertiary)' }}
            aria-label="清空"
          >
            <X className="h-4 w-4" />
          </button>
        )}
        <button
          type="submit"
          className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-[9px] px-3 text-[12.5px] font-medium transition-all duration-150 hover:brightness-110 active:scale-[0.97]"
          style={{
            backgroundColor: input.trim() ? 'var(--accent)' : 'var(--bg-subtle)',
            color: input.trim() ? 'var(--bg-surface)' : 'var(--text-secondary)',
          }}
        >
          <span>检索</span>
          <CornerDownLeft className="h-3 w-3" strokeWidth={2} />
        </button>
      </form>

      {/* 示例词 + 毫秒耗时徽标 */}
      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 px-0.5">
        <div className="flex flex-wrap items-center gap-1.5 text-[12px]">
          <span className="mr-1" style={{ color: 'var(--text-tertiary)' }}>
            试试
          </span>
          {quickHints.map((h) => (
            <button
              key={h}
              type="button"
              onClick={() => runSearch(h)}
              className="rounded-[7px] px-2 py-[3px] transition-colors duration-150 hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
              style={{ color: 'var(--text-secondary)' }}
            >
              {h}
            </button>
          ))}
        </div>

        {result && (
          <span
            className="inline-flex h-[22px] items-center gap-1.5 rounded-[6px] border px-2 tabular-nums text-[11.5px] font-medium"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            <Clock className="h-3 w-3" style={{ color: 'var(--tone-ok)' }} strokeWidth={2} />
            {result.elapsed_ms.toFixed(1)} ms
          </span>
        )}
      </div>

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

      {loading && <div className="mt-7 min-h-[160px]" aria-busy="true" />}

      {!loading && !activeQuery.trim() && (
        <div
          className="bento-card mt-8 px-6 py-16 text-center text-[13.5px]"
          style={{ color: 'var(--text-tertiary)' }}
        >
          输入关键词并回车，立即检索清漪长期记忆与原始对话出处
        </div>
      )}

      {!loading && result && (
        <div className="mt-7 space-y-7">
          {/* 命中事实 */}
          <section>
            <div className="mb-3 flex items-center justify-between px-0.5">
              <h2
                className="text-[13px] font-semibold tracking-[0.02em]"
                style={{ color: 'var(--text-primary)' }}
              >
                命中记忆
              </h2>
              <span className="tabular-nums text-[12px]" style={{ color: 'var(--text-tertiary)' }}>
                {result.matched_beliefs.length} 条
              </span>
            </div>

            {result.matched_beliefs.length === 0 ? (
              <div className="bento-card px-5 py-10 text-center text-[13px]" style={{ color: 'var(--text-tertiary)' }}>
                没有检索到与「{result.query}」直接相关的记忆
              </div>
            ) : (
              <div className="bento-card overflow-hidden">
                <ul>
                  {result.matched_beliefs.map((mb) => (
                    <li
                      key={mb.id}
                      className="border-t first:border-t-0"
                      style={{ borderColor: 'var(--border-subtle)' }}
                    >
                      <button
                        type="button"
                        onClick={() =>
                          onNavigate({
                            view: 'detail',
                            id: mb.id,
                            from: 'recall',
                            fromQuery: activeQuery,
                          })
                        }
                        className="group flex w-full items-start justify-between gap-5 px-5 py-3.5 text-left transition-colors duration-150 hover:bg-[var(--bg-hover)]"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <SourceTag source={mb.source} />
                            <span
                              className="tabular-nums text-[11.5px] font-medium"
                              style={{ color: 'var(--accent)' }}
                            >
                              匹配 {Math.round(mb.score * 100)}%
                            </span>
                          </div>
                          <p
                            className="mt-1.5 text-[14px] leading-[1.6]"
                            style={{ color: 'var(--text-primary)' }}
                          >
                            {mb.proposition}
                          </p>
                        </div>

                        <div className="mt-0.5 flex shrink-0 items-center gap-2.5">
                          <span
                            className="hidden tabular-nums text-[12px] sm:inline"
                            style={{ color: 'var(--text-tertiary)' }}
                          >
                            {formatRelativeTime(mb.last_ts)}
                          </span>
                          <ArrowRight
                            className="h-3.5 w-3.5 opacity-0 transition-all duration-150 group-hover:translate-x-0.5 group-hover:opacity-100"
                            style={{ color: 'var(--text-tertiary)' }}
                            strokeWidth={1.9}
                          />
                        </div>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          {/* 按时间正序排好的原话卡片 */}
          {result.matched_quotes.length > 0 && (
            <section>
              <div className="mb-3 flex items-center justify-between px-0.5">
                <h2
                  className="text-[13px] font-semibold tracking-[0.02em]"
                  style={{ color: 'var(--text-primary)' }}
                >
                  相关原话 · 时间正序
                </h2>
                <span className="tabular-nums text-[12px]" style={{ color: 'var(--text-tertiary)' }}>
                  {result.matched_quotes.length} 条
                </span>
              </div>

              <div className="bento-card overflow-hidden">
                <ul>
                  {result.matched_quotes.map((qItem, i) => (
                    <li
                      key={`${qItem.event_id}-${i}`}
                      className="border-t px-5 py-4 first:border-t-0"
                      style={{ borderColor: 'var(--border-subtle)' }}
                    >
                      <div className="flex items-center justify-between gap-2 text-[12px]">
                        <div className="flex items-center gap-2">
                          <span className="font-medium" style={{ color: 'var(--text-primary)' }}>
                            {qItem.speaker}
                          </span>
                          <span className="tabular-nums" style={{ color: 'var(--text-tertiary)' }}>
                            {formatDateTime(qItem.ts)}
                          </span>
                        </div>
                        <CopyButton text={qItem.quote} compact />
                      </div>
                      <p
                        className="mt-2.5 border-l-2 pl-3.5 text-[14px] leading-[1.68]"
                        style={{ borderColor: 'var(--border-strong)', color: 'var(--text-primary)' }}
                      >
                        「{qItem.quote}」
                      </p>
                    </li>
                  ))}
                </ul>
              </div>
            </section>
          )}

          {/* 可折叠 <心智> 注入预览 */}
          {result.injected_snippet && (
            <section>
              <button
                type="button"
                onClick={() => setSnippetOpen((v) => !v)}
                className="bento-card flex w-full items-center justify-between px-5 py-3.5 text-left transition-colors hover:border-[var(--border-strong)]"
              >
                <span className="font-mono-code text-[13px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                  {'<心智>'} 注入预览
                </span>
                <ChevronDown
                  className={`h-4 w-4 transition-transform duration-150 ${snippetOpen ? 'rotate-180' : ''}`}
                  style={{ color: 'var(--text-tertiary)' }}
                />
              </button>

              {snippetOpen && (
                <div className="bento-card mt-2.5 overflow-hidden">
                  <div
                    className="flex items-center justify-between border-b px-4 py-2"
                    style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-subtle)' }}
                  >
                    <span className="font-mono-code text-[11.5px]" style={{ color: 'var(--text-tertiary)' }}>
                      readonly snippet
                    </span>
                    <CopyButton text={result.injected_snippet} label="复制片段" compact />
                  </div>
                  <pre
                    className="font-mono-code overflow-x-auto p-4 text-[12.5px] leading-[1.7] whitespace-pre-wrap"
                    style={{ color: 'var(--text-primary)' }}
                  >
                    {result.injected_snippet}
                  </pre>
                </div>
              )}
            </section>
          )}
        </div>
      )}
    </div>
  )
}
