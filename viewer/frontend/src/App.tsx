import { useCallback, useEffect, useState } from 'react'
import { api } from './api'
import { TopBar } from './components/TopBar'
import type { DataMode, RouteState } from './types'
import { BeliefsView } from './views/BeliefsView'
import { CommitmentsView } from './views/CommitmentsView'
import { DetailView } from './views/DetailView'
import { EventsView } from './views/EventsView'
import { HomeView } from './views/HomeView'
import { RecallView } from './views/RecallView'

function parseHashRoute(): RouteState {
  const raw = window.location.hash.replace(/^#/, '') || '/'
  const [pathPart, queryPart] = raw.split('?')
  const params = new URLSearchParams(queryPart || '')

  if (pathPart.startsWith('/detail/')) {
    const id = decodeURIComponent(pathPart.slice('/detail/'.length))
    const from = (params.get('from') as 'home' | 'beliefs' | 'recall' | null) || 'home'
    const fromQuery = params.get('fromQuery') || undefined
    return { view: 'detail', id, from, fromQuery }
  }
  if (pathPart === '/beliefs') {
    const tab = (params.get('tab') as 'all' | 'revised' | 'conflicts' | 'drafts' | null) || 'all'
    const status = (params.get('status') as 'active' | 'all' | 'old' | 'inference' | null) || 'active'
    const q = params.get('q') || ''
    return { view: 'beliefs', tab, status, q }
  }
  if (pathPart === '/commitments') {
    return { view: 'commitments' }
  }
  if (pathPart === '/recall') {
    return { view: 'recall', q: params.get('q') || '' }
  }
  if (pathPart === '/events') {
    return { view: 'events', q: params.get('q') || '' }
  }
  return { view: 'home' }
}

function serializeRoute(route: RouteState): string {
  if (route.view === 'home') return '#/'
  if (route.view === 'commitments') return '#/commitments'
  if (route.view === 'recall') {
    const p = new URLSearchParams()
    if (route.q) p.set('q', route.q)
    const qs = p.toString()
    return qs ? `#/recall?${qs}` : '#/recall'
  }
  if (route.view === 'events') {
    const p = new URLSearchParams()
    if (route.q) p.set('q', route.q)
    const qs = p.toString()
    return qs ? `#/events?${qs}` : '#/events'
  }
  if (route.view === 'beliefs') {
    const p = new URLSearchParams()
    if (route.tab && route.tab !== 'all') p.set('tab', route.tab)
    if (route.status && route.status !== 'active') p.set('status', route.status)
    if (route.q) p.set('q', route.q)
    const qs = p.toString()
    return qs ? `#/beliefs?${qs}` : '#/beliefs'
  }
  if (route.view === 'detail') {
    const p = new URLSearchParams()
    if (route.from) p.set('from', route.from)
    if (route.fromQuery) p.set('fromQuery', route.fromQuery)
    const qs = p.toString()
    return `#/detail/${encodeURIComponent(route.id)}${qs ? `?${qs}` : ''}`
  }
  return '#/'
}

export function App() {
  const [route, setRoute] = useState<RouteState>(() => parseHashRoute())
  const [mode, setMode] = useState<DataMode>(() => {
    const urlMode = new URLSearchParams(window.location.search).get('mode')
    if (urlMode === 'demo' || urlMode === 'live') return urlMode
    return 'live'
  })
  const [dark, setDark] = useState<boolean>(() => {
    const urlTheme = new URLSearchParams(window.location.search).get('theme')
    if (urlTheme === 'dark') return true
    if (urlTheme === 'light') return false
    const saved = window.localStorage.getItem('qingyi_theme')
    if (saved === 'dark') return true
    if (saved === 'light') return false
    return false
  })

  useEffect(() => {
    const root = document.documentElement
    if (dark) root.classList.add('dark')
    else root.classList.remove('dark')
    window.localStorage.setItem('qingyi_theme', dark ? 'dark' : 'light')
  }, [dark])

  useEffect(() => {
    const ac = new AbortController()
    api
      .meta(ac.signal)
      .then((meta) => {
        const urlMode = new URLSearchParams(window.location.search).get('mode')
        if (!urlMode && !meta.live_available) {
          setMode('demo')
        }
      })
      .catch(() => {
        // ignore meta fetch error
      })
    return () => ac.abort()
  }, [])

  useEffect(() => {
    const onHashChange = () => setRoute(parseHashRoute())
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  const navigate = useCallback((next: RouteState) => {
    const hash = serializeRoute(next)
    if (window.location.hash !== hash) {
      window.location.hash = hash
    }
    setRoute(next)
    window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior })
  }, [])

  const handleBack = useCallback(() => {
    if (route.view === 'detail') {
      if (route.from === 'beliefs') {
        navigate({ view: 'beliefs', tab: 'all', status: 'active' })
        return
      }
      if (route.from === 'recall') {
        navigate({ view: 'recall', q: route.fromQuery || '' })
        return
      }
    }
    navigate({ view: 'home' })
  }, [route, navigate])

  return (
    <div className="min-h-screen" style={{ backgroundColor: 'var(--bg-canvas)' }}>
      <TopBar
        route={route}
        dark={dark}
        onBack={handleBack}
        onGoHome={() => navigate({ view: 'home' })}
        onToggleDark={() => setDark((v) => !v)}
      />

      <main>
        {route.view === 'home' && <HomeView mode={mode} onNavigate={navigate} />}
        {route.view === 'beliefs' && (
          <BeliefsView
            key={`${mode}-${route.tab || 'all'}-${route.status || 'active'}`}
            mode={mode}
            initialTab={route.tab}
            initialStatus={route.status}
            initialQuery={route.q}
            onNavigate={navigate}
          />
        )}
        {route.view === 'detail' && <DetailView mode={mode} beliefId={route.id} />}
        {route.view === 'commitments' && <CommitmentsView mode={mode} />}
        {route.view === 'recall' && (
          <RecallView mode={mode} initialQuery={route.q} onNavigate={navigate} />
        )}
        {route.view === 'events' && (
          <EventsView key={mode} mode={mode} initialQuery={route.q} />
        )}
      </main>
    </div>
  )
}

export default App
