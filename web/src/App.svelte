<script lang="ts">
  import { onMount } from 'svelte'
  import CameraPage from './lib/CameraPage.svelte'
  import { parseRoute } from './lib/route'
  import Wall from './lib/Wall.svelte'

  let route = $state(parseRoute(location.hash))

  onMount(() => {
    const on = () => (route = parseRoute(location.hash))
    addEventListener('hashchange', on)
    return () => removeEventListener('hashchange', on)
  })
</script>

<main>
  <h1><a href="#/">SG Traffic Scenes</a></h1>
  {#if route.page === 'camera'}
    {#key route.id}
      <CameraPage id={route.id} />
    {/key}
  {:else}
    <Wall />
  {/if}
</main>

<style>
  main {
    max-width: 1080px;
    margin: 0 auto;
    padding: 1.5rem 1rem;
  }
  h1 {
    font: 700 1.4rem var(--mono);
  }
  h1 a {
    color: inherit;
    text-decoration: none;
  }
</style>
