<script lang="ts">
  import type { Chart } from './charts'

  let { title, chart }: { title: string; chart: Chart } = $props()
  const COLORS = ['#f4c21f', '#4aa3df', '#e8743b', '#8fd694', '#b48ead']
  const W = 520
  const H = 140
  const totals = $derived(chart.times.map((_, i) => chart.series.reduce((s, x) => s + x.values[i], 0)))
  const max = $derived(Math.max(1, ...totals))
  const bw = $derived(W / Math.max(1, chart.times.length))
  // Local hour, e.g. "14" for 14:00.
  const hour = (t: string) => String(new Date(t).getHours()).padStart(2, '0')

  const bars = $derived(
    chart.times.map((t, i) => {
      let y = H
      return {
        t,
        parts: chart.series.map((s, k) => {
          const h = (s.values[i] / max) * H
          y -= h
          return { y, h, color: COLORS[k % COLORS.length] }
        }),
      }
    }),
  )
</script>

<figure>
  <figcaption>
    <h3>{title}</h3>
    <span class="key">
      {#each chart.series as s, k}
        <span><i style:background={COLORS[k % COLORS.length]}></i>{s.name}</span>
      {/each}
    </span>
  </figcaption>
  {#if chart.times.length}
    <svg viewBox={`0 0 ${W} ${H + 16}`} role="img" aria-label={title}>
      {#each bars as b, i}
        {#each b.parts as p}
          <rect x={i * bw + 1} y={p.y} width={Math.max(1, bw - 2)} height={p.h} fill={p.color}>
            <title>{hour(b.t)}:00 · {totals[i].toFixed(1)}</title>
          </rect>
        {/each}
        {#if i % 4 === 0}
          <text x={i * bw + bw / 2} y={H + 12} text-anchor="middle">{hour(b.t)}</text>
        {/if}
      {/each}
    </svg>
  {:else}
    <p class="dim">No data for the last 24 hours yet.</p>
  {/if}
</figure>

<style>
  figure {
    margin: 1.5rem 0 0;
  }
  figcaption {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.5rem;
  }
  h3 {
    margin: 0;
    font-size: 0.95rem;
    font-weight: 600;
  }
  .key {
    display: flex;
    gap: 0.9rem;
    font-size: 0.8rem;
    color: var(--dim);
  }
  .key i {
    display: inline-block;
    width: 0.7rem;
    height: 0.7rem;
    margin-right: 0.3rem;
    border-radius: 2px;
  }
  svg {
    width: 100%;
    max-width: 640px;
    margin-top: 0.5rem;
  }
  text {
    fill: var(--dim);
    font-size: 9px;
  }
  .dim {
    color: var(--dim);
    font-size: 0.8rem;
  }
</style>
