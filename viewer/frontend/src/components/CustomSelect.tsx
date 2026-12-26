import { useEffect, useRef, useState } from 'react'
import { Check, ChevronDown } from 'lucide-react'

export interface SelectOption<T extends string> {
  value: T
  label: string
}

interface CustomSelectProps<T extends string> {
  value: T
  options: SelectOption<T>[]
  onChange: (value: T) => void
  ariaLabel?: string
  disabled?: boolean
  title?: string
}

export function CustomSelect<T extends string>({
  value,
  options,
  onChange,
  ariaLabel,
  disabled = false,
  title,
}: CustomSelectProps<T>) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (disabled && open) {
      setOpen(false)
    }
  }, [disabled, open])

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const current = options.find((o) => o.value === value) || options[0]

  return (
    <div ref={ref} className="relative inline-block">
      <button
        type="button"
        disabled={disabled}
        aria-label={ariaLabel}
        aria-disabled={disabled}
        aria-expanded={disabled ? false : open}
        title={title}
        onClick={() => {
          if (disabled) return
          setOpen((v) => !v)
        }}
        className={`inline-flex h-9 min-w-[104px] items-center justify-between gap-2 rounded-xl border px-3 text-[13px] font-medium transition-all duration-150 ${
          disabled ? 'cursor-not-allowed opacity-45' : 'cursor-pointer'
        }`}
        style={{
          backgroundColor: disabled ? 'var(--bg-subtle)' : 'var(--bg-surface)',
          borderColor: !disabled && open ? 'var(--border-strong)' : 'var(--border-subtle)',
          color: disabled ? 'var(--text-tertiary)' : 'var(--text-primary)',
          boxShadow: disabled ? 'none' : '0 1px 2px rgba(0,0,0,0.03)',
        }}
      >
        <span>{current?.label}</span>
        <ChevronDown
          className={`h-3.5 w-3.5 transition-transform duration-150 ${!disabled && open ? 'rotate-180' : ''}`}
          style={{ color: 'var(--text-tertiary)' }}
        />
      </button>

      {!disabled && open && (
        <div
          className="absolute right-0 z-30 mt-1.5 min-w-[132px] overflow-hidden rounded-xl border p-1"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-strong)',
            boxShadow: '0 8px 28px rgba(0, 0, 0, 0.14)',
          }}
          role="listbox"
        >
          {options.map((opt) => {
            const selected = opt.value === value
            return (
              <button
                key={opt.value}
                type="button"
                role="option"
                aria-selected={selected}
                onClick={() => {
                  onChange(opt.value)
                  setOpen(false)
                }}
                className="flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-[13px] transition-colors duration-100"
                style={{
                  backgroundColor: selected ? 'var(--bg-subtle)' : 'transparent',
                  color: selected ? 'var(--text-primary)' : 'var(--text-secondary)',
                  fontWeight: selected ? 500 : 400,
                }}
              >
                <span>{opt.label}</span>
                {selected && <Check className="h-3.5 w-3.5" style={{ color: 'var(--text-primary)' }} />}
              </button>
            )
          })}
        </div>
      )}
    </div>
  )
}
