import { useState } from 'react'
import { Check, Copy } from 'lucide-react'

interface CopyButtonProps {
  text: string
  label?: string
  compact?: boolean
}

export function CopyButton({ text, label = '复制', compact = false }: CopyButtonProps) {
  const [copied, setCopied] = useState(false)

  const handleCopy = async (e: React.MouseEvent) => {
    e.stopPropagation()
    try {
      await navigator.clipboard.writeText(text)
    } catch {
      const ta = document.createElement('textarea')
      ta.value = text
      ta.style.position = 'fixed'
      ta.style.opacity = '0'
      document.body.appendChild(ta)
      ta.select()
      document.execCommand('copy')
      document.body.removeChild(ta)
    }
    setCopied(true)
    window.setTimeout(() => setCopied(false), 1800)
  }

  return (
    <button
      type="button"
      onClick={handleCopy}
      className={`inline-flex items-center gap-1.5 rounded-lg border font-medium transition-all duration-150 active:scale-[0.97] ${
        compact ? 'px-2 py-1 text-[11.5px]' : 'px-2.5 py-1.5 text-[12px]'
      }`}
      style={{
        backgroundColor: copied ? 'rgba(16, 185, 129, 0.1)' : 'var(--bg-surface)',
        borderColor: copied ? 'rgba(16, 185, 129, 0.35)' : 'var(--border-subtle)',
        color: copied ? '#10b981' : 'var(--text-secondary)',
      }}
      title={copied ? '已复制' : label}
    >
      {copied ? (
        <>
          <Check className="h-3.5 w-3.5" strokeWidth={2.3} />
          <span>已复制</span>
        </>
      ) : (
        <>
          <Copy className="h-3.5 w-3.5" strokeWidth={1.8} />
          {!compact && <span>{label}</span>}
        </>
      )}
    </button>
  )
}
