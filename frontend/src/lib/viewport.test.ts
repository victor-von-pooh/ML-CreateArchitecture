import { describe, expect, it, vi } from 'vitest'

import {
  checkEachFrame,
  frameShown,
  READABLE_PADDING,
  READABLE_ZOOM,
  readyToFit,
  startNodes,
  type FrameCheck,
} from './viewport'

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

  it('見せたいノードがあれば, 入力の代わりにそのノードから右を見せる', () => {
    expect(startNodes(row(6), frame(700), frame(500), 'n3')).toEqual(['n3', 'n4'])
    // 縦は, 見せたいノードの高さを中心にする
    const nodes = [...row(2), ...row(2, 1000).map((node) => ({ ...node, id: `low${node.id}` }))]
    expect(startNodes(nodes, frame(1000), frame(400), 'lown0')).toEqual(['lown0', 'lown1'])
    // 全体が入るなら全体を見せ, 無い名前なら入力を基準にする
    expect(startNodes(row(3), frame(900), frame(200), 'n2')).toBeUndefined()
    expect(startNodes(row(6), frame(700), frame(500), 'gone')).toEqual(['n0', 'n1'])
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

  it('今の DOM のノードの大きさが測った大きさと違えば合わせない (前の定義の大きさが残っている)', () => {
    const lookup = new Map([
      ['x', measured(140, 49)],
      ['fc1', measured(190, 78)],
    ])
    const dom = new Map([
      ['x', { width: 140, height: 49 }],
      ['fc1', { width: 220, height: 96 }],
    ])
    expect(readyToFit(['x', 'fc1'], lookup, 948, 673, (id) => dom.get(id))).toBe(false)
    // まだ描いていないノードがある
    expect(
      readyToFit(['x', 'fc1'], lookup, 948, 673, (id) => (id === 'x' ? dom.get(id) : undefined)),
    ).toBe(false)
    dom.set('fc1', { width: 190, height: 78 })
    expect(readyToFit(['x', 'fc1'], lookup, 948, 673, (id) => dom.get(id))).toBe(true)
  })

  it('枠に大きさが無い (② がたたまれている) 間は合わせない', () => {
    const lookup = new Map([['x', measured(140, 49)]])
    expect(readyToFit(['x'], lookup, 0, 673)).toBe(false)
    expect(readyToFit(['x'], lookup, 948, 0)).toBe(false)
  })
})

describe('frameShown', () => {
  it('枠を測るまでと, 大きさが 0 (② がたたまれている) の間は出ていないとみなす', () => {
    expect(frameShown(undefined, true)).toBe(false)
    expect(frameShown({ width: 0, height: 0 }, true)).toBe(false)
    expect(frameShown({ width: 948, height: 0 }, true)).toBe(false)
    expect(frameShown({ width: 948, height: 673 }, true)).toBe(true)
  })

  it('ResizeObserver が無い環境では, 出ているとみなす (合わせが止まらないように)', () => {
    expect(frameShown(undefined, false)).toBe(true)
  })
})

describe('checkEachFrame', () => {
  // 描画を手で進める予定表と時計 (1 回の描画で step ミリ秒進む)
  function frames(step = 16) {
    const queue = new Map<number, () => void>()
    let next = 1
    let time = 0
    return {
      schedule: (callback: () => void) => {
        queue.set(next, callback)
        return next++
      },
      cancel: (id: number) => void queue.delete(id),
      now: () => time,
      run() {
        time += step
        const pending = [...queue.entries()]
        queue.clear()
        for (const [, callback] of pending) callback()
      },
      get size() {
        return queue.size
      },
    }
  }

  it('大きさが食い違う間は次の描画でもう一度確認し, 合ったら合わせる', () => {
    const clock = frames()
    const results: FrameCheck[] = ['wait', 'wait', 'ready']
    const fit = vi.fn()
    checkEachFrame(() => results.shift()!, fit, clock)
    clock.run()
    clock.run()
    expect(fit).not.toHaveBeenCalled()
    clock.run()
    expect(fit).toHaveBeenCalledTimes(1)
    expect(fit).toHaveBeenCalledWith(false)
    expect(clock.size).toBe(0)
  })

  it('回数でなく時間で区切る. 描画の間が長くても, 上限の時間までは待つ', () => {
    // 負荷が高く 1 回の描画に 500ms かかる場合. 2 秒までの 3 回は待つ
    const clock = frames(500)
    const fit = vi.fn()
    checkEachFrame(() => 'wait', fit, { ...clock, limitMs: 2000 })
    clock.run()
    clock.run()
    clock.run()
    expect(fit).not.toHaveBeenCalled()
    clock.run()
    expect(fit).toHaveBeenCalledWith(true)
    expect(clock.size).toBe(0)
  })

  it('描画が速くても, 上限の時間までは合わせない (60 回を超えても待つ)', () => {
    const clock = frames(16)
    const fit = vi.fn()
    checkEachFrame(() => 'wait', fit, { ...clock, limitMs: 2000 })
    for (let index = 0; index < 100; index += 1) clock.run()
    expect(fit).not.toHaveBeenCalled()
    for (let index = 0; index < 30; index += 1) clock.run()
    expect(fit).toHaveBeenCalledTimes(1)
    expect(fit).toHaveBeenCalledWith(true)
  })

  it('上限で合わせた後に測り終えたら, 一度だけ合わせ直す', () => {
    const clock = frames(500)
    const results: FrameCheck[] = ['wait', 'wait', 'wait', 'wait', 'wait', 'ready']
    const seen: boolean[] = []
    const fit = vi.fn()
    const refit = vi.fn()
    checkEachFrame(
      (late) => {
        seen.push(late)
        return results.shift() ?? 'ready'
      },
      fit,
      { ...clock, limitMs: 2000, refit },
    )
    for (let index = 0; index < 4; index += 1) clock.run()
    expect(fit).toHaveBeenCalledWith(true)
    expect(refit).not.toHaveBeenCalled()
    clock.run()
    clock.run()
    expect(refit).toHaveBeenCalledTimes(1)
    expect(fit).toHaveBeenCalledTimes(1)
    expect(clock.size).toBe(0)
    // 上限で合わせた後の確認には, その印を渡す
    expect(seen).toEqual([false, false, false, false, true, true])
  })

  it('上限で合わせた後にユーザーが動かしたら (cancel) 合わせ直さない. 待つ時間を過ぎたらやめる', () => {
    const clock = frames(500)
    const fit = vi.fn()
    const refit = vi.fn()
    let moved = false
    checkEachFrame((late) => (late && moved ? 'cancel' : 'wait'), fit, {
      ...clock,
      limitMs: 2000,
      refit,
    })
    for (let index = 0; index < 4; index += 1) clock.run()
    expect(fit).toHaveBeenCalledWith(true)
    moved = true
    clock.run()
    expect(clock.size).toBe(0)
    expect(refit).not.toHaveBeenCalled()

    // 測り終えないまま待つ時間を過ぎたら, 合わせ直さずにやめる
    const again = frames(1000)
    checkEachFrame(() => 'wait', fit, { ...again, limitMs: 2000, settleMs: 3000, refit })
    for (let index = 0; index < 10; index += 1) again.run()
    expect(again.size).toBe(0)
    expect(refit).not.toHaveBeenCalled()
  })

  it('上限で合わせた後から始めると, 測り終えたときに合わせ直すだけにする', () => {
    const clock = frames()
    const fit = vi.fn()
    const refit = vi.fn()
    checkEachFrame(() => 'ready', fit, { ...clock, late: true, refit })
    clock.run()
    expect(refit).toHaveBeenCalledTimes(1)
    expect(fit).not.toHaveBeenCalled()
  })

  it('取り下げたら合わせない. 止めると, 続けて取った分も消す', () => {
    const clock = frames()
    const fit = vi.fn()
    checkEachFrame(() => 'cancel', fit, clock)
    clock.run()
    expect(fit).not.toHaveBeenCalled()
    expect(clock.size).toBe(0)

    const stop = checkEachFrame(() => 'wait', fit, clock)
    clock.run()
    clock.run()
    expect(clock.size).toBe(1)
    stop()
    expect(clock.size).toBe(0)
    expect(fit).not.toHaveBeenCalled()
  })
})
