import { describe, expect, it } from 'vitest'

import { adjustSummary, changedItems } from './changes'
import type { Spec } from './graph'

const BASE: Spec = {
  format_version: 1,
  inputs: { x: { shape: [4, 16], ui: { x: 0, y: 0 } } },
  nodes: {
    fc: { unit: 'nn.Linear', params: { in_features: 16, out_features: 3 }, inputs: 'x' },
  },
  outputs: { out: 'fc' },
}

describe('changedItems', () => {
  it('同じ定義は 0 で, 位置だけの変更も数えない', () => {
    expect(changedItems(BASE, BASE)).toBe(0)
    const moved: Spec = {
      ...BASE,
      inputs: { x: { shape: [4, 16], ui: { x: 100, y: 50 } } },
      nodes: { fc: { ...BASE.nodes.fc!, ui: { x: 300, y: 0 } } },
    }
    expect(changedItems(BASE, moved)).toBe(0)
    expect(adjustSummary(BASE, moved)).toBe('既定のまま')
  })

  it('足した, 消した, 引数を変えた項目を 1 つずつ数える', () => {
    const changed: Spec = {
      ...BASE,
      nodes: {
        fc: { ...BASE.nodes.fc!, params: { in_features: 16, out_features: 5 } },
        act: { unit: 'nn.ReLU', inputs: 'fc' },
      },
      outputs: {},
    }
    expect(changedItems(BASE, changed)).toBe(3)
    expect(adjustSummary(BASE, changed)).toBe('3 項目を変えた')
  })

  it('部分モデルを足すと数える', () => {
    const withSub: Spec = {
      ...BASE,
      subgraphs: { block: { inputs: {}, nodes: {}, outputs: {} } },
    }
    expect(changedItems(BASE, withSub)).toBe(1)
  })
})
