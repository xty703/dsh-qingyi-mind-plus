import { useEffect, useState } from 'react'
import { CheckCircle2, ChevronDown, Circle } from 'lucide-react'
import { api } from '../api'
import type { CommitmentItem, CommitmentsResponse, DataMode } from '../types'
import { formatDateShort } from '../utils'

interface CommitmentsViewProps {
  mode: DataMode
}

export function CommitmentsView({ mode }: CommitmentsViewProps) {
  const [data, setData] = useState<CommitmentsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [showArchived, setShowArchived] = useState(false)

  useEffect(() => {
    const ac = new AbortController()
    setLoading(true)
    setError(null)
    api
      .commitments(mode, ac.signal)
      .then((res) => {
        setData(res)
        setLoading(false)
      })
      .catch((err) => {
        if (err?.name === 'AbortError') return
        setError(err?.message || '加载失败')
        setLoading(false)
      })
    return () => ac.abort()
  }, [mode])

  const renderCard = (item: CommitmentItem, done: boolean) => {
    const isGoal = item.kind === 'goal'
    return (
      <li
        key={item.id}
        className="flex items-start gap-3 border-t px-5 py-3.5 first:border-t-0"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        {done ? (
          <CheckCircle2
            className="mt-0.5 h-4 w-4 shrink-0"
            style={{ color: 'var(--tone-ok)' }}
            strokeWidth={2}
          />
        ) : (
          <Circle
            className="mt-0.5 h-4 w-4 shrink-0"
            style={{ color: 'var(--text-tertiary)' }}
            strokeWidth={1.9}
          />
        )}
        <div className="min-w-0 flex-1">
          <p
            className={`text-[14px] leading-[1.6] ${done ? 'line-through opacity-70' : ''}`}
            style={{ color: done ? 'var(--text-secondary)' : 'var(--text-primary)' }}
          >
            {item.text}
          </p>
          <div
            className="mt-1.5 flex flex-wrap items-center gap-2 text-[11.5px]"
            style={{ color: 'var(--text-tertiary)' }}
          >
            <span
              className="inline-flex h-[20px] shrink-0 items-center gap-1.5 rounded-[6px] px-1.5 text-[11px] font-medium leading-none"
              style={
                isGoal
                  ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }
                  : { backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }
              }
            >
              <span
                className="h-[5px] w-[5px] rounded-full"
                style={{
                  backgroundColor: isGoal ? 'var(--accent)' : 'var(--text-secondary)',
                  opacity: isGoal ? 0.9 : 0.55,
                }}
              />
              {isGoal ? '目标' : '承诺'}
            </span>
            {item.due_ts ? (
              <span className="tabular-nums">截止 {formatDateShort(item.due_ts)}</span>
            ) : (
              <span className="tabular-nums">记于 {formatDateShort(item.created)}</span>
            )}
          </div>
        </div>
      </li>
    )
  }

  return (
    <div className="animate-page-enter mx-auto max-w-[1080px] px-6 pb-20 pt-8">
      <div>
        <h1 className="qy-page-title">承诺与待办</h1>
        <p className="mt-1 tabular-nums text-[12.5px]" style={{ color: 'var(--text-tertiary)' }}>
          {loading
            ? '正在加载…'
            : `进行中 ${data?.counts.in_progress ?? 0} · 已完成 ${data?.counts.completed ?? 0}`}
        </p>
      </div>

      {error && (
        <div
          className="mt-5 rounded-xl border px-4 py-3 text-[13px]"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--tone-danger-border)',
            color: 'var(--tone-danger)',
          }}
        >
          {error}
        </div>
      )}

      {/* 清爽双栏：进行中 / 已完成 */}
      <div className="mt-6 grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* 左栏：进行中 */}
        <section className="bento-card overflow-hidden">
          <div
            className="flex items-center justify-between border-b px-5 py-3.5"
            style={{ borderColor: 'var(--border-subtle)' }}
          >
            <span
              className="text-[13px] font-semibold tracking-[0.02em]"
              style={{ color: 'var(--text-primary)' }}
            >
              进行中
            </span>
            <span
              className="inline-flex h-[20px] items-center rounded-[6px] px-1.5 tabular-nums text-[11px] font-medium leading-none"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
            >
              {data?.counts.in_progress ?? 0}
            </span>
          </div>

          {loading ? (
            <div className="min-h-[120px]" aria-busy="true" />
          ) : !data?.in_progress.length ? (
            <div className="px-5 py-12 text-center text-[13px]" style={{ color: 'var(--text-tertiary)' }}>
              暂无进行中的事项
            </div>
          ) : (
            <ul>{data.in_progress.map((item) => renderCard(item, false))}</ul>
          )}
        </section>

        {/* 右栏：已完成 */}
        <section className="bento-card overflow-hidden">
          <div
            className="flex items-center justify-between border-b px-5 py-3.5"
            style={{ borderColor: 'var(--border-subtle)' }}
          >
            <span
              className="text-[13px] font-semibold tracking-[0.02em]"
              style={{ color: 'var(--text-primary)' }}
            >
              已完成
            </span>
            <span
              className="inline-flex h-[20px] items-center rounded-[6px] px-1.5 tabular-nums text-[11px] font-medium leading-none"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-secondary)' }}
            >
              {data?.counts.completed ?? 0}
            </span>
          </div>

          {loading ? (
            <div className="min-h-[120px]" aria-busy="true" />
          ) : !data?.completed.length ? (
            <div className="px-5 py-12 text-center text-[13px]" style={{ color: 'var(--text-tertiary)' }}>
              暂无已完成事项
            </div>
          ) : (
            <ul>{data.completed.map((item) => renderCard(item, true))}</ul>
          )}
        </section>
      </div>

      {/* 归档可折叠 */}
      {data && data.archived.length > 0 && (
        <section className="mt-6">
          <button
            type="button"
            onClick={() => setShowArchived((v) => !v)}
            className="inline-flex items-center gap-1.5 text-[12.5px] font-medium transition-colors duration-150 hover:text-[var(--text-primary)]"
            style={{ color: 'var(--text-tertiary)' }}
          >
            <span>已归档 ({data.archived.length})</span>
            <ChevronDown className={`h-4 w-4 transition-transform duration-150 ${showArchived ? 'rotate-180' : ''}`} />
          </button>
          {showArchived && (
            <div className="bento-card mt-3 overflow-hidden">
              <ul>{data.archived.map((item) => renderCard(item, true))}</ul>
            </div>
          )}
        </section>
      )}
    </div>
  )
}
