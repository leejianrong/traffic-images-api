import { svelte } from '@sveltejs/vite-plugin-svelte'
import { defineConfig } from 'vite'

// In dev, /api goes to the local sgtraffic-server (see ../server/README.md).
export default defineConfig({
  plugins: [svelte()],
  server: { proxy: { '/api': process.env.SGT_API ?? 'http://127.0.0.1:8765' } },
})
