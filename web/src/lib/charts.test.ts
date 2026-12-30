import { expect, test } from 'vitest'
import { flowByDirection, mixByCategory } from './charts'

test('flow groups lanes by destination', () => {
  const c = flowByDirection({
    lanes: { a: 'North', b: 'North', c: 'South', d: '' },
    points: [{ t: 't1', frames: 2, lanes: { a: 1, b: 2, c: 0.5, d: 1 } }],
  })
  expect(c.series).toEqual([
    { name: 'North', values: [3] },
    { name: 'Other', values: [1] },
    { name: 'South', values: [0.5] },
  ])
})

test('mix has one series per category, zero when absent', () => {
  const c = mixByCategory({
    points: [
      { t: 't1', categories: { car: 2 } },
      { t: 't2', categories: { car: 1, motorbike: 1 } },
    ],
  })
  expect(c.series).toEqual([
    { name: 'Cars', values: [2, 1] },
    { name: 'Motorbikes', values: [0, 1] },
  ])
})
