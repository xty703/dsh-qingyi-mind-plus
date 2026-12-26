import { useEffect, useState } from 'react'
import { ChevronDown, GitCommitHorizontal, MessageSquareQuote } from 'lucide-react'
import { api } from '../api'
import { CopyButton } from '../components/CopyButton'
import { SourceTag } from '../components/SourceTag'
import type { DataMode, DetailResponse } from '../types'
import { computeInlineDiff, formatDateShort, formatDateTime, statusLabel } from '../utils'

interface DetailViewProps {
  mode: DataMode
  beliefId: string
}

export function DetailView({ mode, beliefId }: DetailViewProps) {
  const [data, setData] = useState<DetailResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [quotesOpen, setQuotesOpen] = useState(true)

  useEffect(() => {
    const ac = new AbortController()
    setLoading(true)
    setError(null)
    api
      .detail(mode, beliefId, ac.signal)
      .then((res) => {
        setData(res)
        setLoading(false)
      })
      .catch((err) => {
        if (err?.name === 'AbortError') return
        setError(err?.message || '无法加载记忆详情')
        setLoading(false)
      })
    return () => ac.abort()
  }, [mode, beliefId])

  if (loading) {
    return (
      <div className="mx-auto max-w-[920px] px-6 py-10">
        <div className="min-h-[200px]" aria-busy="true" />
      </div>
    )
  }

  if (error || !data) {
    return (
      <div className="mx-auto max-w-[920px] px-6 py-12">
        <div
          className="bento-card px-6 py-8 text-center text-[13.5px]"
          style={{
            color: error ? 'var(--tone-danger)' : 'var(--text-secondary)',
            borderColor: error ? 'var(--tone-danger-border)' : 'var(--border-subtle)',
          }}
        >
          {error || '未找到该条记忆'}
        </div>
      </div>
    )
  }

  const { belief, belief_revision: revisions, claim_span: spans } = data
  const st = statusLabel(belief.status)
  const confPct = Math.round((belief.confidence || 0) * 100)

  return (
    <div className="animate-page-enter mx-auto max-w-[920px] px-6 pb-20 pt-8">
      {/* 顶部命题主卡 */}
      <section className="bento-card p-6 sm:p-7">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className="inline-flex h-[20px] shrink-0 items-center gap-1.5 rounded-[6px] px-1.5 text-[11px] font-medium leading-none"
              style={{
                backgroundColor: st.active ? 'var(--tone-ok-bg)' : 'var(--bg-subtle)',
                color: st.active ? 'var(--tone-ok)' : 'var(--text-secondary)',
              }}
            >
              <span
                className="h-[5px] w-[5px] rounded-full"
                style={{
                  backgroundColor: st.active ? 'var(--tone-ok)' : 'var(--text-tertiary)',
                  opacity: st.active ? 0.9 : 0.6,
                }}
              />
              {st.text}
            </span>
            <SourceTag source={belief.source} />
            <span className="font-mono-code text-[11.5px]" style={{ color: 'var(--text-tertiary)' }}>
              {belief.id}
            </span>
          </div>

          <CopyButton text={belief.proposition} label="复制记忆" />
        </div>

        <h1
          className="mt-5 text-[20px] font-semibold leading-[1.55] tracking-[0.005em] sm:text-[22px]"
          style={{ color: 'var(--text-primary)', fontFamily: 'var(--font-display)' }}
        >
          {belief.proposition}
        </h1>

        <div
          className="mt-6 flex flex-wrap items-center gap-x-6 gap-y-2 border-t pt-4 text-[12.5px]"
          style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-tertiary)' }}
        >
          <span className="tabular-nums">首次记录 {formatDateShort(belief.first_ts)}</span>
          <span className="tabular-nums">最近更新 {formatDateTime(belief.last_ts)}</span>
          <span className="inline-flex items-center gap-2 tabular-nums">
            <span>置信度 {confPct}%</span>
            <span
              className="inline-block h-1.5 w-14 overflow-hidden rounded-full"
              style={{ backgroundColor: 'var(--bg-subtle)' }}
            >
              <span
                className="block h-full rounded-full"
                style={{
                  width: `${Math.min(100, Math.max(0, confPct))}%`,
                  backgroundColor: 'var(--accent)',
                }}
              />
            </span>
          </span>
          {belief.subject_qq && (
            <span className="font-mono-code text-[12px]">主体 {belief.subject_qq}</span>
          )}
        </div>
      </section>

      {/* Codex 风格红绿代码 Diff 修订历程 */}
      <section className="mt-7">
        <div className="mb-3 flex items-center justify-between px-0.5">
          <div className="flex items-center gap-2">
            <GitCommitHorizontal className="h-4 w-4" style={{ color: 'var(--text-secondary)' }} strokeWidth={1.9} />
            <h2
              className="text-[13px] font-semibold tracking-[0.02em]"
              style={{ color: 'var(--text-primary)' }}
            >
              修订历程
            </h2>
            <span
              className="inline-flex h-[20px] items-center rounded-[6px] px-1.5 tabular-nums text-[11px] font-medium leading-none"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
            >
              {revisions.length}
            </span>
          </div>
        </div>

        {revisions.length === 0 ? (
          <div
            className="bento-card px-5 py-6 text-[13px]"
            style={{ color: 'var(--text-tertiary)' }}
          >
            该条记忆尚未发生修订，保持初始记录。
          </div>
        ) : (
          <div className="space-y-4">
            {revisions.map((rev, idx) => {
              const { oldTokens, newTokens } = computeInlineDiff(rev.old_text || '', rev.new_text || '')
              return (
                <article key={rev.id || idx} className="bento-card overflow-hidden">
                  {/* Diff 头部栏 */}
                  <div
                    className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5"
                    style={{
                      backgroundColor: 'var(--bg-subtle)',
                      borderColor: 'var(--border-subtle)',
                    }}
                  >
                    <div className="flex items-center gap-2.5">
                      <span
                        className="font-mono-code rounded-[6px] px-1.5 py-0.5 text-[11px] font-medium"
                        style={{
                          backgroundColor: 'var(--bg-surface)',
                          color: 'var(--text-secondary)',
                          border: '1px solid var(--border-subtle)',
                        }}
                      >
                        #{idx + 1}
                      </span>
                      <span className="text-[12.5px] font-medium" style={{ color: 'var(--text-primary)' }}>
                        {rev.reason || '记忆内容更新'}
                      </span>
                    </div>
                    <span className="tabular-nums text-[12px]" style={{ color: 'var(--text-tertiary)' }}>
                      {formatDateTime(rev.ts)}
                    </span>
                  </div>

                  {/* Codex 红绿 Diff 对比块 */}
                  <div className="font-mono-code text-[13.5px] leading-[1.7]">
                    {/* 旧表述 (-) */}
                    <div
                      className="flex gap-3 px-4 py-3"
                      style={{
                        backgroundColor: 'var(--diff-del-bg)',
                        borderLeft: '3px solid var(--diff-del-border)',
                        color: 'var(--diff-del-text)',
                      }}
                    >
                      <span className="select-none font-semibold opacity-75">−</span>
                      <div className="min-w-0 flex-1 whitespace-pre-wrap break-words">
                        {oldTokens.map((tk, i) =>
                          tk.type === 'del' ? (
                            <mark
                              key={i}
                              className="rounded-[3px] px-[1px]"
                              style={{
                                backgroundColor: 'var(--diff-del-mark)',
                                color: 'inherit',
                              }}
                            >
                              {tk.text}
                            </mark>
                          ) : (
                            <span key={i}>{tk.text}</span>
                          ),
                        )}
                      </div>
                    </div>

                    {/* 新表述 (+) */}
                    <div
                      className="flex gap-3 border-t px-4 py-3"
                      style={{
                        backgroundColor: 'var(--diff-add-bg)',
                        borderTopColor: 'var(--border-subtle)',
                        borderLeft: '3px solid var(--diff-add-border)',
                        color: 'var(--diff-add-text)',
                      }}
                    >
                      <span className="select-none font-semibold opacity-75">+</span>
                      <div className="min-w-0 flex-1 whitespace-pre-wrap break-words">
                        {newTokens.map((tk, i) =>
                          tk.type === 'add' ? (
                            <mark
                              key={i}
                              className="rounded-[3px] px-[1px]"
                              style={{
                                backgroundColor: 'var(--diff-add-mark)',
                                color: 'inherit',
                              }}
                            >
                              {tk.text}
                            </mark>
                          ) : (
                            <span key={i}>{tk.text}</span>
                          ),
                        )}
                      </div>
                    </div>
                  </div>
                </article>
              )
            })}
          </div>
        )}
      </section>

      {/* 可折叠逐字原句溯源 */}
      <section className="mt-7">
        <button
          type="button"
          onClick={() => setQuotesOpen((v) => !v)}
          className="mb-3 flex w-full items-center justify-between px-0.5 text-left"
        >
          <div className="flex items-center gap-2">
            <MessageSquareQuote className="h-4 w-4" style={{ color: 'var(--text-secondary)' }} strokeWidth={1.9} />
            <h2
              className="text-[13px] font-semibold tracking-[0.02em]"
              style={{ color: 'var(--text-primary)' }}
            >
              逐字原句出处
            </h2>
            <span
              className="inline-flex h-[20px] items-center rounded-[6px] px-1.5 tabular-nums text-[11px] font-medium leading-none"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
            >
              {spans.length}
            </span>
          </div>
          <span
            className="inline-flex items-center gap-1 text-[12px]"
            style={{ color: 'var(--text-tertiary)' }}
          >
            <span>{quotesOpen ? '收起' : '展开'}</span>
            <ChevronDown
              className={`h-4 w-4 transition-transform duration-150 ${quotesOpen ? 'rotate-180' : ''}`}
            />
          </span>
        </button>

        {quotesOpen && (
          <div className="bento-card overflow-hidden">
            {spans.length === 0 ? (
              <div className="px-5 py-6 text-[13px]" style={{ color: 'var(--text-tertiary)' }}>
                暂无可展示的逐字原句
              </div>
            ) : (
              <ul>
                {spans.map((sp, i) => (
                  <li
                    key={`${sp.event_id}-${i}`}
                    className="border-t px-5 py-4 first:border-t-0"
                    style={{ borderColor: 'var(--border-subtle)' }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2 text-[12px]">
                        <span className="font-medium" style={{ color: 'var(--text-primary)' }}>
                          {sp.speaker || '记录'}
                        </span>
                        <span className="tabular-nums" style={{ color: 'var(--text-tertiary)' }}>
                          {formatDateTime(sp.ts)}
                        </span>
                        {sp.relation && (
                          <span
                            className="inline-flex h-[20px] items-center rounded-[6px] px-1.5 text-[11px] font-medium leading-none"
                            style={{
                              backgroundColor: 'var(--bg-subtle)',
                              color: 'var(--text-secondary)',
                            }}
                          >
                            {sp.relation === 'support'
                              ? '佐证'
                              : sp.relation === 'historical'
                                ? '早期原话'
                                : sp.relation}
                          </span>
                        )}
                      </div>
                      <CopyButton text={sp.quote} compact />
                    </div>

                    <blockquote
                      className="mt-2.5 border-l-2 pl-3.5 text-[14px] leading-[1.68]"
                      style={{
                        borderColor: 'var(--border-strong)',
                        color: 'var(--text-primary)',
                      }}
                    >
                      「{sp.quote}」
                    </blockquote>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </section>
    </div>
  )
}
