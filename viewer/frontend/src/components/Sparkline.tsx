import { useId } from 'react'
import type { TrendPoint } from '../types'

interface SparklineProps {
  data: TrendPoint[]
  height?: number
}

export function Sparkline({ data, height = 34 }: SparklineProps) {
  const gradId = useId()
  const points = data.length ? data : []
  if (points.length < 2) {
    return <div style={{ height }} className="w-full" />
  }

  const values = points.map((d) => d.events || 0)
  const max = Math.max(...values, 1)
  const min = Math.min(...values, 0)
  const range = Math.max(max - min, 1)
  const width = 180
  const padY = 4

  const coords = values.map((v, i) => {
    const x = (i / (values.length - 1)) * width
    const y = padY + (1 - (v - min) / range) * (height - padY * 2)
    return { x, y }
  })

  // 生成平滑三次贝塞尔路径
  let linePath = `M ${coords[0].x.toFixed(1)} ${coords[0].y.toFixed(1)}`
  for (let i = 1; i < coords.length; i++) {
    const prev = coords[i - 1]
    const curr = coords[i]
    const cx = ((prev.x + curr.x) / 2).toFixed(1)
    linePath += ` C ${cx} ${prev.y.toFixed(1)}, ${cx} ${curr.y.toFixed(1)}, ${curr.x.toFixed(1)} ${curr.y.toFixed(1)}`
  }

  const areaPath = `${linePath} L ${width} ${height} L 0 ${height} Z`
  const last = coords[coords.length - 1]

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full overflow-visible"
      style={{ height }}
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="currentColor" stopOpacity="0.16" />
          <stop offset="100%" stopColor="currentColor" stopOpacity="0.0" />
        </linearGradient>
      </defs>
      <path d={areaPath} fill={`url(#${gradId})`} />
      <path
        d={linePath}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        vectorEffect="non-scaling-stroke"
      />
      <circle cx={last.x} cy={last.y} r="2.3" fill="currentColor" />
    </svg>
  )
}
