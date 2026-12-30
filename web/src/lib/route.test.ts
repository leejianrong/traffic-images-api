import { expect, test } from 'vitest'
import { parseRoute } from './route'

test('routes', () => {
  expect(parseRoute('')).toEqual({ page: 'wall' })
  expect(parseRoute('#/')).toEqual({ page: 'wall' })
  expect(parseRoute('#/camera/2704')).toEqual({ page: 'camera', id: '2704' })
  expect(parseRoute('#/camera/')).toEqual({ page: 'wall' })
})
