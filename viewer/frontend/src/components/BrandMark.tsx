import { useId } from 'react'

interface BrandMarkProps {
  size?: number
  className?: string
}

/**
 * 清漪品牌图标：墨青圆角方砖上，一滴水落下，激起由实到虚的三道涟漪。
 * 「清」取水滴的干净轮廓，「漪」取逐层淡出的波纹；与 public/favicon.svg 同源。
 */
export function BrandMark({ size = 26, className }: BrandMarkProps) {
  const uid = useId().replace(/:/g, '')
  const tileId = `qy-tile-${uid}`
  const sheenId = `qy-sheen-${uid}`

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={tileId} x1="16" y1="0" x2="16" y2="32" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#2F5A55" />
          <stop offset="1" stopColor="#1A3431" />
        </linearGradient>
        <linearGradient id={sheenId} x1="16" y1="0" x2="16" y2="16" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#FFFFFF" stopOpacity="0.14" />
          <stop offset="1" stopColor="#FFFFFF" stopOpacity="0" />
        </linearGradient>
      </defs>
      <rect width="32" height="32" rx="8.5" fill={`url(#${tileId})`} />
      <rect x="0.5" y="0.5" width="31" height="31" rx="8" stroke={`url(#${sheenId})`} />
      <path
        d="M16 6.8C16 6.8 13.5 9.9 13.5 11.85a2.5 2.5 0 0 0 5 0C18.5 9.9 16 6.8 16 6.8Z"
        fill="#F3EFE6"
      />
      <ellipse cx="16" cy="20.6" rx="4.6" ry="1.45" stroke="#F3EFE6" strokeWidth="1.25" />
      <path
        d="M7.2 20.6a8.8 3.1 0 0 0 17.6 0"
        stroke="#F3EFE6"
        strokeOpacity="0.55"
        strokeWidth="1.15"
        strokeLinecap="round"
      />
      <path
        d="M3.9 21.1a12.1 4.5 0 0 0 24.2 0"
        stroke="#F3EFE6"
        strokeOpacity="0.22"
        strokeWidth="1.05"
        strokeLinecap="round"
      />
    </svg>
  )
}
