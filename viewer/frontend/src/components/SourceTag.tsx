import { sourceLabel } from '../utils'

/** 来源标签：统一的小号色点胶囊，浅色/暗色共用语义色变量 */
export function SourceTag({ source, className = '' }: { source?: string | null; className?: string }) {
  const src = sourceLabel(source)
  const color =
    src.tone === 'verified' ? 'var(--tone-ok)' : src.tone === 'warn' ? 'var(--tone-warn)' : 'var(--text-secondary)'
  const bg =
    src.tone === 'verified' ? 'var(--tone-ok-bg)' : src.tone === 'warn' ? 'var(--tone-warn-bg)' : 'var(--bg-subtle)'
  return (
    <span
      className={`inline-flex h-[20px] shrink-0 items-center gap-1.5 rounded-[6px] px-1.5 text-[11px] font-medium leading-none ${className}`}
      style={{ backgroundColor: bg, color }}
    >
      <span
        className="h-[5px] w-[5px] rounded-full"
        style={{ backgroundColor: color, opacity: src.tone === 'neutral' ? 0.55 : 0.9 }}
      />
      {src.text}
    </span>
  )
}
