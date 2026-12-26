import { ArrowLeft, ChevronRight, Moon, Sun } from 'lucide-react'
import type { RouteState } from '../types'
import { BrandMark } from './BrandMark'

interface TopBarProps {
  route: RouteState
  dark: boolean
  onBack: () => void
  onGoHome: () => void
  onToggleDark: () => void
}

export function TopBar({
  route,
  dark,
  onBack,
  onGoHome,
  onToggleDark,
}: TopBarProps) {
  const isHome = route.view === 'home'

  const backLabel =
    route.view === 'detail' && route.from === 'beliefs'
      ? '返回记忆列表'
      : route.view === 'detail' && route.from === 'recall'
        ? '返回检索结果'
        : '返回首页'

  const crumbs: string[] = (() => {
    if (route.view === 'beliefs') return ['记忆列表']
    if (route.view === 'commitments') return ['承诺与待办']
    if (route.view === 'recall') return ['实时检索']
    if (route.view === 'events') return ['已收录对话']
    if (route.view === 'detail') return route.from === 'beliefs' ? ['记忆列表', '详情'] : ['记忆详情']
    return []
  })()

  return (
    <header
      className="sticky top-0 z-40 border-b backdrop-blur-xl backdrop-saturate-150"
      style={{
        backgroundColor: 'var(--bg-topbar)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      <div className="mx-auto flex h-[52px] max-w-[1080px] items-center justify-between px-6">
        {/* 左侧：品牌区 或 返回 + 面包屑 */}
        <div className="flex min-w-0 items-center gap-3">
          {isHome ? (
            <button
              type="button"
              onClick={onGoHome}
              className="group flex items-center gap-2.5 rounded-lg py-1 text-left focus:outline-none"
            >
              <BrandMark
                size={24}
                className="shrink-0 rounded-[7px] shadow-[0_1px_2px_rgba(20,40,38,0.18)] transition-transform duration-200 group-hover:scale-[1.04]"
              />
              <span className="flex items-baseline gap-2">
                <span
                  className="text-[15px] font-semibold leading-none tracking-[0.08em]"
                  style={{ color: 'var(--text-primary)' }}
                >
                  清漪
                </span>
                <span
                  className="text-[10.5px] font-medium leading-none tracking-[0.18em] uppercase"
                  style={{ color: 'var(--text-tertiary)' }}
                >
                  Qingyi
                </span>
              </span>
            </button>
          ) : (
            <div className="flex min-w-0 items-center gap-2">
              <button
                type="button"
                onClick={onBack}
                className="group inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] font-medium transition-colors duration-150 hover:bg-[var(--bg-subtle)] active:scale-[0.98]"
                style={{ color: 'var(--text-primary)' }}
              >
                <ArrowLeft
                  className="h-3.5 w-3.5 transition-transform duration-150 group-hover:-translate-x-0.5"
                  strokeWidth={2}
                />
                <span>{backLabel}</span>
              </button>
              <span className="h-4 w-px" style={{ backgroundColor: 'var(--border-strong)' }} />
              <nav className="hidden min-w-0 items-center gap-1 pl-1 text-[13px] sm:flex">
                {crumbs.map((c, i) => (
                  <span key={c} className="flex min-w-0 items-center gap-1">
                    {i > 0 && (
                      <ChevronRight className="h-3 w-3 shrink-0" style={{ color: 'var(--text-tertiary)' }} strokeWidth={2} />
                    )}
                    <span
                      className="truncate"
                      style={{ color: i === crumbs.length - 1 ? 'var(--text-secondary)' : 'var(--text-tertiary)' }}
                    >
                      {c}
                    </span>
                  </span>
                ))}
              </nav>
            </div>
          )}
        </div>

        {/* 右侧：只读状态 + 浅色/暗色切换 */}
        <div className="flex items-center gap-3">
          <span
            className="hidden items-center gap-1.5 text-[12px] sm:inline-flex"
            style={{ color: 'var(--text-tertiary)' }}
            title="面板以只读方式访问本地记忆库"
          >
            <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: 'var(--accent)' }} />
            只读
          </span>
          <button
            type="button"
            onClick={onToggleDark}
            aria-label={dark ? '切换浅色外观' : '切换暗色外观'}
            title={dark ? '切换浅色外观' : '切换暗色外观'}
            className="flex h-8 w-8 items-center justify-center rounded-lg transition-colors duration-150 hover:bg-[var(--bg-subtle)] active:scale-[0.96]"
            style={{ color: 'var(--text-secondary)' }}
          >
            {dark ? <Sun className="h-[15px] w-[15px]" strokeWidth={1.8} /> : <Moon className="h-[15px] w-[15px]" strokeWidth={1.8} />}
          </button>
        </div>
      </div>
    </header>
  )
}
