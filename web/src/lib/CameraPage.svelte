<script lang="ts">
  import { onMount } from 'svelte'
  import { loadFlow, loadLatest, loadMix, loadScene, watchFrames, type Latest } from './api'
  import { flowByDirection, mixByCategory, type Chart } from './charts'
  import SceneCanvas from './SceneCanvas.svelte'
  import StackedBars from './StackedBars.svelte'
  import { Traffic } from './sim'
  import type { Scene } from './types'

  let { id }: { id: string } = $props()
  let scene = $state<Scene | null>(null)
  let latest = $state<Latest | null>(null)
  let traffic = $state<Traffic | null>(null)
  let error = $state('')
  let flow = $state<Chart | null>(null)
  let mix = $state<Chart | null>(null)

  async function refresh() {
    latest = await loadLatest(id)
    if (latest && traffic) {
      traffic.setCongestion(latest.congestion)
      traffic.setTargets(latest.lanes.map((l) => ({ ...l })))
    }
  }

  async function loadCharts() {
    const [f, m] = await Promise.all([loadFlow(id), loadMix(id)])
    flow = f && flowByDirection(f)
    mix = m && mixByCategory(m)
  }

  onMount(() => {
    loadCharts().catch(() => {})
    const charts = setInterval(() => loadCharts().catch(() => {}), 5 * 60_000)
    loadScene(id).then(
      (s) => {
        scene = s
        traffic = new Traffic(s)
        refresh().catch(() => {})
      },
      () => (error = `Camera ${id} has no scene yet.`),
    )
    const stop = watchFrames((f) => f.camera_id === id && refresh())
    return () => {
      stop()
      clearInterval(charts)
    }
  })
</script>

<a class="back" href="#/">← All cameras</a>
{#if error}
  <p class="dim">{error}</p>
{:else if scene}
  <h2>{scene.title}</h2>
  <SceneCanvas {scene} traffic={traffic ?? undefined} />
  <p class="stats">
    {#if latest}
      {latest.vehicles} vehicles · congestion {latest.congestion}/100
    {:else}
      waiting for live data…
    {/if}
  </p>
  {#if flow}<StackedBars title="Direction of travel" chart={flow} />{/if}
  {#if mix}<StackedBars title="Vehicle types" chart={mix} />{/if}
  <footer class="dim">{scene.attribution}</footer>
{:else}
  <p class="dim">loading…</p>
{/if}

<style>
  .back {
    color: var(--dim);
    font-size: 0.85rem;
    text-decoration: none;
  }
  h2 {
    font-size: 1rem;
    font-weight: 500;
    color: var(--dim);
  }
  .stats {
    font-family: var(--mono);
  }
  .dim {
    color: var(--dim);
    font-size: 0.8rem;
  }
</style>
