export function formatRelativeTime(ts?: number | null): string {
  if (!ts) return '未知时间'
  const diff = Date.now() / 1000 - ts
  if (diff < 60) return '刚刚'
  if (diff < 3600) return `${Math.floor(diff / 60)} 分钟前`
  if (diff < 86400) return `${Math.floor(diff / 3600)} 小时前`
  if (diff < 86400 * 30) return `${Math.floor(diff / 86400)} 天前`
  return formatDateShort(ts)
}

export function formatDateShort(ts?: number | null): string {
  if (!ts) return '—'
  const d = new Date(ts * 1000)
  const y = d.getFullYear()
  const m = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  return `${y}-${m}-${day}`
}

export function formatDateTime(ts?: number | null): string {
  if (!ts) return '—'
  const d = new Date(ts * 1000)
  const m = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  const hh = String(d.getHours()).padStart(2, '0')
  const mm = String(d.getMinutes()).padStart(2, '0')
  return `${m}-${day} ${hh}:${mm}`
}

export function formatNumber(n?: number | null): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '0'
  return n.toLocaleString('zh-CN')
}

export function sourceLabel(source?: string | null): { text: string; tone: 'neutral' | 'verified' | 'warn' } {
  const s = (source || '').trim()
  if (s === 'user_quote') return { text: '用户原话', tone: 'neutral' }
  if (s === 'tool_verified' || s === 'ali_tool') return { text: '工具验证', tone: 'verified' }
  if (s === 'assistant_inference') return { text: '待核推测', tone: 'warn' }
  if (s.startsWith('diary:') || s.startsWith('handnote:') || s.startsWith('archive') || s.startsWith('md_merge:')) {
    return { text: '归档沉淀', tone: 'neutral' }
  }
  return { text: s || '记录', tone: 'neutral' }
}

export function statusLabel(status?: string | null): { text: string; active: boolean } {
  if (status === 'active') return { text: '活跃', active: true }
  if (status === 'superseded') return { text: '已替代', active: false }
  if (status === 'invalidated') return { text: '已失效', active: false }
  return { text: status || '历史', active: false }
}

export interface DiffToken {
  type: 'same' | 'del' | 'add'
  text: string
}

/**
 * 轻量的字符级 LCS Diff，用于把修订前后的中文句子差异精准标亮。
 */
export function computeInlineDiff(oldText: string, newText: string): {
  oldTokens: DiffToken[]
  newTokens: DiffToken[]
} {
  const a = Array.from(oldText || '')
  const b = Array.from(newText || '')

  // 过长文本退化为整句展示，避免 O(n*m) 卡顿
  if (a.length * b.length > 40000) {
    return {
      oldTokens: [{ type: 'del', text: oldText }],
      newTokens: [{ type: 'add', text: newText }],
    }
  }

  const m = a.length
  const n = b.length
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0))

  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) dp[i][j] = dp[i + 1][j + 1] + 1
      else dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1])
    }
  }

  const oldTokens: DiffToken[] = []
  const newTokens: DiffToken[] = []
  const push = (arr: DiffToken[], type: DiffToken['type'], ch: string) => {
    const last = arr[arr.length - 1]
    if (last && last.type === type) last.text += ch
    else arr.push({ type, text: ch })
  }

  let i = 0
  let j = 0
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      push(oldTokens, 'same', a[i])
      push(newTokens, 'same', b[j])
      i++
      j++
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      push(oldTokens, 'del', a[i])
      i++
    } else {
      push(newTokens, 'add', b[j])
      j++
    }
  }
  while (i < m) {
    push(oldTokens, 'del', a[i++])
  }
  while (j < n) {
    push(newTokens, 'add', b[j++])
  }

  return { oldTokens, newTokens }
}
