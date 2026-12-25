<script lang="ts">
  import { lanePosition, type Traffic } from './sim'
  import { drawVehicle } from './sprites'
  import type { Scene } from './types'

  let { scene, traffic }: { scene: Scene; traffic?: Traffic } = $props()
  let canvas: HTMLCanvasElement
  let cars: HTMLCanvasElement

  // One text label per destination, anchored where its lanes leave the frame.
  const labels = $derived.by(() => {
    const groups = new Map<string, { x: number; y: number; n: number; toward: boolean }>()
    for (const lane of scene.lanes) {
      if (!lane.destination) continue
      const end = lane.points[lane.points.length - 1]
      const g = groups.get(lane.destination) ?? { x: 0, y: 0, n: 0, toward: lane.toward_camera }
      g.x += end[0]
      g.y += end[1]
      g.n += 1
      groups.set(lane.destination, g)
    }
    const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
    return [...groups].map(([text, g]) => ({
      text,
      toward: g.toward,
      left: clamp((g.x / g.n / scene.width) * 100, 14, 86),
      top: clamp((g.y / g.n / scene.height) * 100, 8, 92),
    }))
  })

  $effect(() => {
    const ctx = canvas.getContext('2d')!
    canvas.width = scene.width
    canvas.height = scene.height
    scene.rows.forEach((row, y) => {
      for (let x = 0; x < row.length; x++) {
        ctx.fillStyle = scene.palette[row[x]]
        ctx.fillRect(x, y, 1, 1)
      }
    })
  })

  // Vehicles live on their own canvas so the background is painted once.
  $effect(() => {
    if (!traffic) return
    const tr = traffic
    const ctx = cars.getContext('2d')!
    cars.width = scene.width
    cars.height = scene.height
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches
    let last = performance.now()
    let raf = 0
    const draw = () => {
      ctx.clearRect(0, 0, scene.width, scene.height)
      const placed = tr.vehicles.map((v) => ({ v, p: lanePosition(scene.lanes[v.lane], v.t) }))
      placed.sort((a, b) => a.p.y - b.p.y)
      for (const { v, p } of placed) {
        const away = !scene.lanes[v.lane].toward_camera
        drawVehicle(ctx, v.category, v.paint, p.x, p.y, p.scale, scene.width, away)
      }
    }
    const frame = (now: number) => {
      tr.step(Math.min(0.1, (now - last) / 1000))
      last = now
      draw()
      raf = requestAnimationFrame(frame)
    }
    if (still) draw()
    else raf = requestAnimationFrame(frame)
    return () => cancelAnimationFrame(raf)
  })
</script>

<div class="frame" style:aspect-ratio="{scene.width} / {scene.height}">
  <canvas bind:this={canvas} aria-label={scene.title}></canvas>
  <canvas class="cars" bind:this={cars} aria-hidden="true"></canvas>
  {#each labels as l (l.text)}
    <span class="label" style:left="{l.left}%" style:top="{l.top}%">
      {l.toward ? '↓' : '↑'} {l.text}
    </span>
  {/each}
</div>

<style>
  .frame {
    position: relative;
    width: 100%;
    max-width: 960px;
    border: 2px solid var(--edge);
    background: #000;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
    image-rendering: pixelated;
  }
  .cars {
    position: absolute;
    inset: 0;
  }
  .label {
    position: absolute;
    transform: translate(-50%, -50%);
    padding: 0.15em 0.5em;
    font: 600 0.8rem/1.2 var(--mono);
    color: #fff;
    background: rgb(0 0 0 / 0.65);
    border-radius: 3px;
    white-space: nowrap;
  }
</style>
