import type { Lane, LaneCount, Scene } from './types'

export type Category = 'car' | 'bus_truck' | 'motorbike'

export interface Vehicle {
  id: number
  lane: number
  category: Category
  t: number // 0..1 along the lane, in the direction of travel
  speed: number // cells per second at this vehicle's cruise
  paint: number // palette index, cosmetic
  leaving: boolean // count dropped: finish the lane, don't respawn
}

export interface Placed {
  x: number
  y: number
  scale: number
}

/** Cars per second the lane's start has room to spawn, as a fraction of lane length. */
const GAP = 0.09
const CRUISE = 11 // scene cells per second on an empty road, at 120 columns

/** Point at fraction `t` of the way along a lane, by arc length (mirrors scene.py). */
export function lanePosition(lane: Lane, t: number): Placed {
  const pts = lane.points
  const lens: number[] = []
  let total = 0
  for (let i = 1; i < pts.length; i++) {
    const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
    lens.push(l)
    total += l
  }
  let target = Math.min(1, Math.max(0, t)) * total
  for (let i = 0; i < lens.length; i++) {
    if (lens[i] > 0 && target <= lens[i]) {
      const f = target / lens[i]
      const [a, b] = [pts[i], pts[i + 1]]
      return {
        x: a[0] + (b[0] - a[0]) * f,
        y: a[1] + (b[1] - a[1]) * f,
        scale: a[2] + (b[2] - a[2]) * f,
      }
    }
    target -= lens[i]
  }
  const last = pts[pts.length - 1]
  return { x: last[0], y: last[1], scale: last[2] }
}

function laneLength(lane: Lane): number {
  let total = 0
  for (let i = 1; i < lane.points.length; i++) {
    total += Math.hypot(
      lane.points[i][0] - lane.points[i - 1][0],
      lane.points[i][1] - lane.points[i - 1][1],
    )
  }
  return total
}

const CATEGORIES: Category[] = ['car', 'bus_truck', 'motorbike']

/** Moves vehicles along a scene's lanes so each lane holds what the camera last counted. */
export class Traffic {
  vehicles: Vehicle[] = []
  private targets = new Map<string, number>() // `${lane}|${category}` -> n
  private lengths: number[]
  private nextId = 1
  private congestion = 0
  private seeded = false

  constructor(
    private scene: Scene,
    private rand: () => number = Math.random,
  ) {
    this.lengths = scene.lanes.map(laneLength)
  }

  setCongestion(score: number) {
    this.congestion = Math.min(100, Math.max(0, score))
  }

  setTargets(counts: LaneCount[]) {
    this.targets.clear()
    for (const c of counts) {
      if (!CATEGORIES.includes(c.category as Category)) continue
      if (!this.scene.lanes.some((l) => l.name === c.lane)) continue
      this.targets.set(`${c.lane}|${c.category}`, c.n)
    }
    if (!this.seeded) {
      this.seeded = true
      this.populate()
    }
    this.retire()
  }

  /** Advance by `dt` seconds. */
  step(dt: number) {
    const k = this.scene.width / 120
    const slow = 1.15 - (this.congestion / 100) * 0.85
    for (let li = 0; li < this.scene.lanes.length; li++) {
      const inLane = this.vehicles.filter((v) => v.lane === li).sort((a, b) => b.t - a.t)
      let ahead: Vehicle | undefined
      for (const v of inLane) {
        let t = v.t + ((v.speed * slow * k * dt) / this.lengths[li])
        if (ahead && t > ahead.t - GAP) t = Math.max(v.t, ahead.t - GAP)
        v.t = t
        ahead = v
      }
    }
    this.vehicles = this.vehicles.filter((v) => v.t < 1)
    this.respawn()
  }

  private count(laneName: string, category: Category): number {
    const li = this.scene.lanes.findIndex((l) => l.name === laneName)
    return this.vehicles.filter((v) => v.lane === li && v.category === category && !v.leaving).length
  }

  private make(li: number, category: Category, t: number): Vehicle {
    return {
      id: this.nextId++,
      lane: li,
      category,
      t,
      speed: CRUISE * (0.85 + this.rand() * 0.3) * (category === 'bus_truck' ? 0.9 : 1),
      paint: Math.floor(this.rand() * 7),
      leaving: false,
    }
  }

  private roomAt(li: number, t: number): boolean {
    return this.vehicles.every((v) => v.lane !== li || Math.abs(v.t - t) >= GAP)
  }

  /** First fill: scatter vehicles along their lanes so the road isn't empty at load. */
  private populate() {
    for (const [key, n] of this.targets) {
      const [name, category] = key.split('|') as [string, Category]
      const li = this.scene.lanes.findIndex((l) => l.name === name)
      for (let i = 0, tries = 0; i < n && tries < 50 * n; tries++) {
        const t = this.rand() * 0.9
        if (this.roomAt(li, t)) {
          this.vehicles.push(this.make(li, category, t))
          i++
        }
      }
    }
  }

  private respawn() {
    for (const [key, n] of this.targets) {
      const [name, category] = key.split('|') as [string, Category]
      const li = this.scene.lanes.findIndex((l) => l.name === name)
      if (this.count(name, category) < n && this.roomAt(li, 0)) {
        this.vehicles.push(this.make(li, category, 0))
      }
    }
  }

  private retire() {
    for (const [key, n] of this.targets) {
      const [name, category] = key.split('|') as [string, Category]
      const li = this.scene.lanes.findIndex((l) => l.name === name)
      const live = this.vehicles.filter((v) => v.lane === li && v.category === category && !v.leaving)
      live.sort((a, b) => b.t - a.t)
      for (const v of live.slice(0, Math.max(0, live.length - n))) v.leaving = true
    }
    // Lanes the camera no longer counts anything in.
    for (const v of this.vehicles) {
      const key = `${this.scene.lanes[v.lane].name}|${v.category}`
      if (!this.targets.has(key)) v.leaving = true
    }
  }
}
