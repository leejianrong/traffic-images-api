<script lang="ts">
  import { onMount } from 'svelte'
  import { loadLatest, loadScene, watchFrames, type Latest } from './lib/api'
  import SceneCanvas from './lib/SceneCanvas.svelte'
  import { Traffic } from './lib/sim'
  import type { Scene } from './lib/types'

  const CAMERA = '2704'
  let scene = $state<Scene | null>(null)
  let latest = $state<Latest | null>(null)
  let traffic = $state<Traffic | null>(null)
  let error = $state('')

  async function refresh() {
    latest = await loadLatest(CAMERA)
    if (latest && traffic) {
      traffic.setCongestion(latest.congestion)
      traffic.setTargets(latest.lanes.map((l) => ({ ...l })))
    }
  }

  onMount(() => {
    loadScene(CAMERA).then(
      (s) => {
        scene = s
        traffic = new Traffic(s)
        refresh().catch(() => {})
      },
      (e) => (error = String(e)),
    )
    return watchFrames((f) => f.camera_id === CAMERA && refresh())
  })
</script>

<main>
  <h1>SG Traffic Scenes</h1>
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
    <footer class="dim">{scene.attribution}</footer>
  {:else}
    <p class="dim">loading…</p>
  {/if}
</main>

<style>
  main {
    max-width: 960px;
    margin: 0 auto;
    padding: 1.5rem 1rem;
  }
  h1 {
    font: 700 1.4rem var(--mono);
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
