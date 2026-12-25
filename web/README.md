# web

Vite + Svelte 5 + TypeScript front end for the live pixel-art camera scenes.

```bash
pnpm install
pnpm dev      # proxies /api to the server on :8765 (override with SGT_API)
pnpm check && pnpm test && pnpm build
```

Scene art lives in `../src/sgtraffic/scenes/`; regenerate `public/scenes/*.json`
with `uv run python scripts/export_scenes.py` from the repo root.
