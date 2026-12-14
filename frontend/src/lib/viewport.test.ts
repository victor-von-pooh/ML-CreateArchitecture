import { describe, expect, it } from 'vitest'

import { READABLE_PADDING, READABLE_ZOOM, readyToFit, startNodes } from './viewport'

/** 横に 300 ずつ並べたノード (幅 200, 高さ 100 を測ってある) */
function row(count: number, y = 0) {
  return Array.from({ length: count }, (_, index) => ({
    id: `n${index}`,
    position: { x: index * 300, y },
    measured: { width: 200, height: 100 },
  }))
}

// 余白を除いて, 読める倍率で 1 つの向きに見える長さが length になる枠の長さ
const frame = (length: number) => length * READABLE_ZOOM * (1 + READABLE_PADDING)

describe('startNodes', () => {
  it('ノードの一番小さい文字 (10px) が 12px 以上になる倍率', () => {
    expect(10 * READABLE_ZOOM).toBeGreaterThanOrEqual(12)
  })

  it('全体が枠に入るなら全体を見せる', () => {
    expect(startNodes(row(3), frame(900), frame(200))).toBeUndefined()
    expect(startNodes([], 1200, 800)).toBeUndefined()
  })

  it('横に入らないなら, 入力から余白を除いた幅に入るノードだけを見せる', () => {
    // 見える幅 700 には, 0 から 600 + 200 = 800 の n2 は入らない
    expect(startNodes(row(6), frame(700), frame(500))).toEqual(['n0', 'n1'])
  })

  it('狭い幅でも, 入力 (一番左のノード) は必ず見せる', () => {
    const nodes = [...row(4), { id: 'x', position: { x: -300, y: 0 } }]
    expect(startNodes(nodes, 200, frame(500))).toEqual(['x'])
  })

  it('縦に入らないなら, 入力の高さを中心に入るノードだけを見せる', () => {
    // 縦に 1000 ずつ離れた 2 行. 見える高さ 400 には, 入力 (n0) の行だけが入る
    const nodes = [...row(2), ...row(2, 1000).map((node) => ({ ...node, id: `low${node.id}` }))]
    expect(startNodes(nodes, frame(1000), frame(400))).toEqual(['n0', 'n1'])
  })

  it('測っていないノードは広めに見積もる', () => {
    const nodes = row(3).map(({ id, position }) => ({ id, position }))
    // 見積もりの幅 260 では, 300 + 260 = 560 の n1 は見える幅 550 に入らない
    expect(startNodes(nodes, frame(550), frame(500))).toEqual(['n0'])
  })
})

describe('readyToFit', () => {
  const measured = (width?: number, height?: number) => ({ measured: { width, height } })

  it('今のノードが全て測ってあり, 枠に大きさがあれば合わせる', () => {
    const lookup = new Map([
      ['x', measured(140, 49)],
      ['fc1', measured(190, 78)],
    ])
    expect(readyToFit(['x', 'fc1'], lookup, 948, 673)).toBe(true)
  })

  it('React Flow がまだ前のノードを持っている間は合わせない', () => {
    // 白紙の定義の入力だけが入っていて, 開いた例のノードはまだ無い
    const lookup = new Map([['x', measured(140, 49)]])
    expect(readyToFit(['x', 'fc1', 'head'], lookup, 948, 673)).toBe(false)
    // 前の定義のノードが残っている
    const stale = new Map([
      ['x', measured(140, 49)],
      ['old', measured(190, 78)],
    ])
    expect(readyToFit(['x'], stale, 948, 673)).toBe(false)
  })

  it('測っていないノードがあれば合わせない', () => {
    const lookup = new Map([
      ['x', measured(140, 49)],
      ['fc1', measured()],
    ])
    expect(readyToFit(['x', 'fc1'], lookup, 948, 673)).toBe(false)
  })

  it('枠に大きさが無い (② がたたまれている) 間は合わせない', () => {
    const lookup = new Map([['x', measured(140, 49)]])
    expect(readyToFit(['x'], lookup, 0, 673)).toBe(false)
    expect(readyToFit(['x'], lookup, 948, 0)).toBe(false)
  })
})
