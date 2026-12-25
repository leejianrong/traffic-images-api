import type { Category } from './sim'

const PAINT = ['#d9dce0', '#f0efe8', '#2f5f93', '#b2372f', '#2a2a30', '#dcb43a', '#3f8a5f']
const GLASS = '#1d2a3a'
const TYRE = '#14161a'

/** Width in columns of a vehicle at lane scale 1 on a 120-column scene. */
const BASE: Record<Category, { w: number; h: number }> = {
  car: { w: 9, h: 5.4 },
  bus_truck: { w: 11, h: 9 },
  motorbike: { w: 4, h: 5 },
}

function shade(hex: string, f: number): string {
  const n = parseInt(hex.slice(1), 16)
  const c = (v: number) => Math.max(0, Math.min(255, Math.round(v * f)))
  return `rgb(${c(n >> 16)},${c((n >> 8) & 255)},${c(n & 255)})`
}

/**
 * Draw one vehicle with its bottom-centre at (x, y), in scene pixels.
 * `away` shows the rear (travelling away from the camera), otherwise the front.
 * Everything is axis-aligned rects on whole pixels, so it stays pixel art at any zoom.
 */
export function drawVehicle(
  ctx: CanvasRenderingContext2D,
  category: Category,
  paint: number,
  x: number,
  y: number,
  scale: number,
  sceneWidth: number,
  away: boolean,
) {
  const k = (scale * sceneWidth) / 120
  const w = Math.max(2, Math.round(BASE[category].w * k))
  const h = Math.max(2, Math.round(BASE[category].h * k))
  const left = Math.round(x - w / 2)
  const top = Math.round(y - h)
  const body = PAINT[paint % PAINT.length]
  const r = (c: string, dx: number, dy: number, rw: number, rh: number) => {
    ctx.fillStyle = c
    ctx.fillRect(left + dx, top + dy, rw, rh)
  }

  if (w < 4 || category === 'motorbike') {
    r(body, 0, 0, w, h)
    r(TYRE, Math.floor(w / 2) - (w > 2 ? 0 : 0), h - Math.max(1, Math.round(h / 3)), 1, Math.max(1, Math.round(h / 3)))
    return
  }
  const wheel = Math.max(1, Math.round(h / 5))
  r('rgba(0,0,0,0.28)', 0, h - 1, w, 1) // ground shadow
  r(shade(body, 0.8), 0, 0, w, h - wheel) // body shell, darker underside
  r(body, 1, 0, w - 2, Math.max(1, h - wheel - 1))
  const glassTop = Math.max(1, Math.round(h * 0.12))
  const glassH = Math.max(1, Math.round(h * (category === 'bus_truck' ? 0.3 : 0.32)))
  if (category === 'bus_truck' && away) {
    r(shade(body, 0.9), 1, 0, w - 2, h - wheel) // flat box rear
  } else {
    r(GLASS, 1, glassTop, w - 2, glassH)
  }
  const lamp = away ? '#e0392b' : '#f5f2c8'
  const lampY = h - wheel - Math.max(1, Math.round(h * 0.22))
  r(lamp, 0, lampY, Math.max(1, Math.round(w / 5)), 1)
  r(lamp, w - Math.max(1, Math.round(w / 5)), lampY, Math.max(1, Math.round(w / 5)), 1)
  r(TYRE, 0, h - wheel, Math.max(1, Math.round(w / 4)), wheel)
  r(TYRE, w - Math.max(1, Math.round(w / 4)), h - wheel, Math.max(1, Math.round(w / 4)), wheel)
}
