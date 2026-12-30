<script lang="ts">
  import { onMount } from 'svelte'
  import { loadLatest, loadScene, watchFrames, type Latest } from './api'
  import SceneCanvas from './SceneCanvas.svelte'
  import { Traffic } from './sim'
  import type { Scene } from './types'

  let { id }: { id: string } = $props()
  let scene = $state<Scene | null>(null)
  let latest = $state<Latest | null>(null)
  let traffic = $state<Traffic | null>(null)
  let error = $state('')

  async function refresh() {
    latest = await loadLatest(id)
    if (latest && traffic) {
      traffic.setCongestion(latest.congestion)
      traffic.setTargets(latest.lanes.map((l) => ({ ...l })))
    }
  }

  onMount(() => {
    loadScene(id).then(
      (s) => {
        scene = s
        traffic = new Traffic(s)
        refresh().catch(() => {})
      },
      () => (error = `Camera ${id} has no scene yet.`),
    )
    return watchFrames((f) => f.camera_id === id && refresh())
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
