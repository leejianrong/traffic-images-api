import type { Flow, Mix } from './api'

export interface Series {
  name: string
  values: number[]
}

export interface Chart {
  times: string[]
  series: Series[]
}

/** Vehicles per frame by where each lane leads. Lanes with no destination are "Other". */
export function flowByDirection(flow: Flow): Chart {
  const names = [...new Set(Object.values(flow.lanes).map((d) => d || 'Other'))].sort()
  return {
    times: flow.points.map((p) => p.t),
    series: names.map((name) => ({
      name,
      values: flow.points.map((p) =>
        Object.entries(p.lanes)
          .filter(([lane]) => (flow.lanes[lane] || 'Other') === name)
          .reduce((sum, [, n]) => sum + n, 0),
      ),
    })),
  }
}

const LABEL: Record<string, string> = { car: 'Cars', bus_truck: 'Buses & trucks', motorbike: 'Motorbikes' }

/** Vehicles per frame by type. */
export function mixByCategory(mix: Mix): Chart {
  const keys = [...new Set(mix.points.flatMap((p) => Object.keys(p.categories)))].sort()
  return {
    times: mix.points.map((p) => p.t),
    series: keys.map((k) => ({ name: LABEL[k] ?? k, values: mix.points.map((p) => p.categories[k] ?? 0) })),
  }
}
