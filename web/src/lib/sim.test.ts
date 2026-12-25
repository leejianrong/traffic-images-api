import { describe, expect, it } from 'vitest'
import { lanePosition, Traffic } from './sim'
import type { Scene } from './types'

const scene: Scene = {
  camera_id: 't',
  title: 't',
  width: 120,
  height: 68,
  palette: {},
  rows: [],
  attribution: 'x',
  lanes: [
    { name: 'a', destination: '', toward_camera: false, points: [[0, 60, 1], [0, 20, 0.5]] },
    { name: 'b', destination: '', toward_camera: true, points: [[50, 10, 0.2], [50, 70, 1.4]] },
  ],
}
function lcg(seed = 7) {
  return () => (seed = (seed * 48271) % 2147483647) / 2147483647
}
const counts = (lane: string, n: number, category = 'car') => ({ lane, destination: '', category, n })
const run = (tr: Traffic, secs: number) => {
  for (let i = 0; i < secs * 20; i++) tr.step(0.05)
}
const live = (tr: Traffic, li: number) => tr.vehicles.filter((v) => v.lane === li && !v.leaving).length

describe('lanePosition', () => {
  it('interpolates position and scale by arc length', () => {
    const p = lanePosition(scene.lanes[0], 0.5)
    expect(p).toEqual({ x: 0, y: 40, scale: 0.75 })
  })
  it('clamps outside 0..1', () => {
    expect(lanePosition(scene.lanes[1], 2).y).toBe(70)
    expect(lanePosition(scene.lanes[1], -1).y).toBe(10)
  })
})

describe('Traffic', () => {
  it('holds each lane at the counted number while cars come and go', () => {
    const tr = new Traffic(scene, lcg())
    tr.setTargets([counts('a', 3), counts('b', 2)])
    expect([live(tr, 0), live(tr, 1)]).toEqual([3, 2])
    run(tr, 60)
    expect(live(tr, 0)).toBe(3)
    expect(live(tr, 1)).toBe(2)
  })

  it('lets extra cars drive out when the count drops', () => {
    const tr = new Traffic(scene, lcg())
    tr.setTargets([counts('a', 4)])
    tr.setTargets([counts('a', 1)])
    expect(live(tr, 0)).toBe(1)
    run(tr, 60)
    expect(tr.vehicles.filter((v) => v.lane === 0)).toHaveLength(1)
  })

  it('never lets a car pass the one ahead', () => {
    const tr = new Traffic(scene, lcg())
    tr.setTargets([counts('a', 5)])
    for (let i = 0; i < 400; i++) {
      tr.step(0.05)
      const ts = tr.vehicles.filter((v) => v.lane === 0).map((v) => v.t).sort((x, y) => x - y)
      for (let j = 1; j < ts.length; j++) expect(ts[j] - ts[j - 1]).toBeGreaterThan(0)
    }
  })

  it('ignores lanes and categories the scene does not have', () => {
    const tr = new Traffic(scene, lcg())
    tr.setTargets([counts('nope', 3), counts('a', 2, 'person'), counts('', 1)])
    expect(tr.vehicles).toHaveLength(0)
  })

  it('moves slower when congested', () => {
    const fast = new Traffic(scene, () => 0.5)
    const slow = new Traffic(scene, () => 0.5)
    slow.setCongestion(90)
    for (const t of [fast, slow]) t.setTargets([counts('a', 1)])
    fast.vehicles[0].t = slow.vehicles[0].t = 0.1
    fast.step(0.5)
    slow.step(0.5)
    expect(slow.vehicles[0].t).toBeLessThan(fast.vehicles[0].t)
  })
})
