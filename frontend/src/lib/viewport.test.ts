import { describe, expect, it } from 'vitest'

import { READABLE_ZOOM, startNodes } from './viewport'

/** 横に 260 ずつ並べたノード */
function row(count: number) {
  return Array.from({ length: count }, (_, index) => ({
    id: `n${index}`,
    position: { x: index * 260, y: 0 },
  }))
}

describe('startNodes', () => {
  it('ノードの一番小さい文字 (10px) が 12px 以上になる倍率', () => {
    expect(10 * READABLE_ZOOM).toBeGreaterThanOrEqual(12)
  })

  it('全体が幅に入るなら全体を見せる', () => {
    expect(startNodes(row(3), 1200)).toBeUndefined()
    expect(startNodes([], 1200)).toBeUndefined()
  })

  it('入らないなら, 一番左から幅に入るノードだけを見せる', () => {
    // 900 / 1.2 = 750 の幅には, 0 から 520 + 220 = 740 までの 3 つが入る
    expect(startNodes(row(6), 900)).toEqual(['n0', 'n1', 'n2'])
  })

  it('狭い幅でも, 一番左のノード (入力) は必ず見せる', () => {
    const nodes = [...row(4), { id: 'x', position: { x: -300, y: 50 } }]
    expect(startNodes(nodes, 200)).toEqual(['x'])
  })

  it('測った幅があれば, 見積もりの代わりに使う', () => {
    const nodes = row(4).map((node) => ({ ...node, measured: { width: 100 } }))
    // 864 / 1.2 = 720 の幅には, 0 から 520 + 100 = 620 までの 3 つが入る
    expect(startNodes(nodes, 864)).toEqual(['n0', 'n1', 'n2'])
  })
})
