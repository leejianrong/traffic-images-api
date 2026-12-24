<script lang="ts">
  import type { Scene } from './types'

  let { scene }: { scene: Scene } = $props()
  let canvas: HTMLCanvasElement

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
</script>

<div class="frame" style:aspect-ratio="{scene.width} / {scene.height}">
  <canvas bind:this={canvas} aria-label={scene.title}></canvas>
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
