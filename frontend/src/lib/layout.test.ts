import { describe, expect, it } from 'vitest'

import type { Spec, UnitSpec } from './graph'
import { arrangeSpec, freeSpot, layoutPositions, placeMissing } from './layout'

/** テスト用の部品 (入力ポートと, 1 つの出力ポート) */
function unit(name: string, inputs: string[], variadic = false): UnitSpec {
  return {
    name,
    category: 'test',
    source: 'test',
    description: '',
    params: [],
    inputs: inputs.map((port) => ({ name: port, description: '', optional: false, variadic })),
    outputs: [{ name: 'out', description: '', optional: false, variadic: false }],
    forward_params: [],
    extra_params: false,
    available: true,
    reason: '',
  }
}

const units = new Map([
  ['nn.Linear', unit('nn.Linear', ['input'])],
  ['op.Add', unit('op.Add', ['xs'], true)],
])

// 残差のつなぎ方 (x → fc1 → fc2, x と fc2 を足す)
const residual: Spec = {
  format_version: 1,
  name: 'residual',
  inputs: { x: { shape: [4, 8] } },
  nodes: {
    add: { unit: 'op.Add', inputs: { xs: ['x', 'fc2'] } },
    fc1: { unit: 'nn.Linear', inputs: { input: 'x' } },
    fc2: { unit: 'nn.Linear', inputs: { input: 'fc1' } },
  },
  outputs: { y: 'add' },
}

describe('layout', () => {
  it('つながりの深さで段に分け, 出力は最後の段', () => {
    const positions = layoutPositions(residual, units)
    const x = (id: string) => positions.get(id)!.x
    expect(x('x')).toBeLessThan(x('fc1'))
    expect(x('fc1')).toBeLessThan(x('fc2'))
    expect(x('fc2')).toBeLessThan(x('add'))
    expect(x('add')).toBeLessThan(x('output:y'))
    // x から add への飛び越すつなぎがまたぐ段 (fc1, fc2) は下げる
    const y = (id: string) => positions.get(id)!.y
    expect(y('fc1')).toBeGreaterThan(y('x'))
    expect(y('fc2')).toBeGreaterThan(y('add'))
  })

  it('並べ直した位置を ui に書き, 循環があっても止まる', () => {
    const arranged = arrangeSpec(residual, units)
    expect(arranged.nodes.fc1!.ui).toEqual(layoutPositions(residual, units).get('fc1'))
    expect(arranged.ui?.outputs?.y).toBeDefined()
    const cycle: Spec = {
      ...residual,
      nodes: {
        a: { unit: 'nn.Linear', inputs: { input: 'b' } },
        b: { unit: 'nn.Linear', inputs: { input: 'a' } },
      },
      outputs: {},
    }
    expect(layoutPositions(cycle, units).size).toBe(3)
  })

  it('位置の無いものにだけ位置を書く', () => {
    const partly: Spec = {
      ...residual,
      nodes: { ...residual.nodes, fc1: { ...residual.nodes.fc1!, ui: { x: 999, y: 5 } } },
    }
    const placed = placeMissing(partly, units)
    expect(placed.nodes.fc1!.ui).toEqual({ x: 999, y: 5 })
    expect(placed.nodes.fc2!.ui).toEqual(layoutPositions(partly, units).get('fc2'))
    expect(placed.inputs.x!.ui).toBeDefined()
    expect(placed.ui?.outputs?.y).toBeDefined()
  })

  it('置いてあるものと重ならない近くの位置を選ぶ', () => {
    expect(freeSpot([], { x: 0, y: 0 })).toEqual({ x: 0, y: 0 })
    const placed = { x: 0, y: 0, width: 200, height: 100 }
    const spot = freeSpot([placed], { x: 10, y: 10 })
    expect(spot).not.toEqual({ x: 10, y: 10 })
    expect(Math.abs(spot.y - 10) + Math.abs(spot.x - 10)).toBeLessThanOrEqual(240)
    // 返した位置は置いてあるものと重ならない
    const apart =
      spot.x >= placed.x + placed.width ||
      spot.x + 200 <= placed.x ||
      spot.y >= placed.y + placed.height ||
      spot.y + 100 <= placed.y
    expect(apart).toBe(true)
    // 見えている範囲の外は選ばない (空きが無ければ望む位置)
    const bounds = { x: 0, y: 0, width: 220, height: 120 }
    expect(freeSpot([placed], { x: 10, y: 10 }, undefined, bounds)).toEqual({ x: 10, y: 10 })
  })

  it('段が多い場合は折り返して下の行に続ける', () => {
    const nodes: Spec['nodes'] = {}
    let previous = 'x'
    for (let index = 1; index <= 10; index += 1) {
      nodes[`fc${index}`] = { unit: 'nn.Linear', inputs: { input: previous } }
      previous = `fc${index}`
    }
    const chain: Spec = { ...residual, nodes, outputs: { y: previous } }
    const positions = layoutPositions(chain, units)
    const xs = [...positions.values()].map((point) => point.x)
    const ys = new Set([...positions.values()].map((point) => point.y))
    expect(Math.max(...xs)).toBeLessThan(40 + 8 * 300)
    expect(ys.size).toBeGreaterThan(1)
    expect(positions.get('fc10')!.y).toBeGreaterThan(positions.get('fc1')!.y)
  })
})
