export type Route = { page: 'wall' } | { page: 'camera'; id: string }

/** Hash routes: `#/` is the wall, `#/camera/2704` a single camera. */
export function parseRoute(hash: string): Route {
  const m = /^#\/camera\/([\w-]+)/.exec(hash)
  return m ? { page: 'camera', id: m[1] } : { page: 'wall' }
}
