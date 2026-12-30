<script lang="ts">
  import { onMount } from 'svelte'
  import { loadCameras, loadScene, type CameraInfo } from './api'
  import SceneCanvas from './SceneCanvas.svelte'
  import type { Scene } from './types'

  let cameras = $state<CameraInfo[]>([])
  let scenes = $state<Record<string, Scene>>({})
  let error = $state('')
  let loaded = $state(false)

  async function refresh() {
    try {
      cameras = (await loadCameras()).sort(
        (a, b) => Number(b.has_scene) - Number(a.has_scene) || b.congestion - a.congestion,
      )
      error = ''
      for (const c of cameras) {
        if (c.has_scene && !scenes[c.camera_id]) {
          scenes[c.camera_id] = await loadScene(c.camera_id)
        }
      }
    } catch (e) {
      error = 'Could not reach the server.'
    }
    loaded = true
  }

  onMount(() => {
    refresh()
    const t = setInterval(refresh, 30_000)
    return () => clearInterval(t)
  })
</script>

<h2>Cameras</h2>
{#if error}
  <p class="dim">{error}</p>
{:else if loaded && !cameras.length}
  <p class="dim">No camera data yet. The poller stores its first frame within a minute of starting.</p>
{/if}
<ul class="wall">
  {#each cameras as c (c.camera_id)}
    <li>
      <a href={`#/camera/${c.camera_id}`}>
        <div class="art">
          {#if scenes[c.camera_id]}
            <SceneCanvas scene={scenes[c.camera_id]} />
          {:else}
            <div class="blank">scene coming soon</div>
          {/if}
        </div>
        <div class="meta">
          <strong>{c.name}</strong>
          <span class="dim">{c.expressway}</span>
          <span class="num">{c.vehicles} vehicles · {c.congestion}/100</span>
        </div>
      </a>
    </li>
  {/each}
</ul>

<style>
  h2 {
    font-size: 1rem;
    font-weight: 500;
    color: var(--dim);
  }
  .wall {
    list-style: none;
    padding: 0;
    margin: 0;
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 1rem;
  }
  a {
    display: block;
    color: inherit;
    text-decoration: none;
    border: 1px solid var(--edge);
    border-radius: 6px;
    overflow: hidden;
  }
  a:hover,
  a:focus-visible {
    border-color: var(--dim);
  }
  .art {
    aspect-ratio: 16 / 9;
    background: #0b0d12;
  }
  .blank {
    height: 100%;
    display: grid;
    place-items: center;
    color: var(--dim);
    font-size: 0.8rem;
  }
  .meta {
    display: grid;
    padding: 0.5rem 0.75rem;
    gap: 0.1rem;
  }
  .num {
    font-family: var(--mono);
    font-size: 0.85rem;
  }
  .dim {
    color: var(--dim);
    font-size: 0.8rem;
  }
</style>
