import { describe, expect, it } from 'vitest'

import type { Issue } from '../api/client'
import { emptySpec, type Spec } from './graph'
import { isUnstarted, shownIssues, stillUnused, unusedInputs, withoutUnused } from './issues'

/** 確認の結果の 1 件 */
function issue(code: string, severity: 'error' | 'warning' = 'error'): Issue {
  return { severity, code, message: code, node: null, location: null, subgraph: null }
}

const START = [issue('no_nodes'), issue('no_outputs'), issue('unused_input', 'warning')]

describe('shownIssues', () => {
  it('何も作っていない定義では, 部品, 出力が無いことと入力を使っていないことを出さない', () => {
    const spec = emptySpec()
    expect(isUnstarted(spec)).toBe(true)
    expect(shownIssues(spec, [...START, issue('bad_input')])).toEqual([issue('bad_input')])
  })

  it('部品, 出力, 部分モデルのどれかがあれば全て出す', () => {
    const base = emptySpec()
    for (const spec of [
      { ...base, nodes: { fc: { unit: 'nn.Linear' } } },
      { ...base, outputs: { out: 'x' } },
      { ...base, subgraphs: { sub: emptySpec('sub') } },
    ]) {
      expect(isUnstarted(spec)).toBe(false)
      expect(shownIssues(spec, START)).toEqual(START)
    }
  })
})

/** 使っていない入力の注意 (inner があれば, その部分モデルの中) */
function unusedIssue(name: string, inner: string | null = null): Issue {
  return {
    severity: 'warning',
    code: 'unused_input',
    message: `入力 ${name} は使われていません。`,
    node: null,
    location: inner === null ? `inputs.${name}` : `subgraphs.${inner}.inputs.${name}`,
    subgraph: inner,
  }
}

/** 入力 x を部品 head につなぎ, 入力 pitch をどこにもつないでいない定義 */
function wired(over: Partial<Spec> = {}): Spec {
  return {
    ...emptySpec(),
    inputs: { x: { shape: [4, 16] }, pitch: { shape: [4, 1] } },
    nodes: { head: { unit: 'nn.Linear', inputs: 'x' } },
    outputs: { logits: 'head' },
    ...over,
  }
}

const INNER = {
  inputs: { h: { shape: [4, 16] }, mask: { shape: [4, 1] } },
  nodes: { fc: { unit: 'nn.Linear', inputs: 'h' } },
  outputs: { o: 'fc' },
}

describe('unusedInputs', () => {
  it('確認の結果のうち, 使っていない入力だけを, つないであるかを添えて選ぶ', () => {
    // 同じ入力を指す, ほかの種類の確認の結果
    const shape = { ...unusedIssue('pitch'), code: 'bad_shape' }
    const issues = [shape, unusedIssue('pitch')]
    expect(unusedInputs(wired(), issues)).toEqual([
      { name: 'pitch', sub: null, connected: false, message: '入力 pitch は使われていません。' },
    ])
    // つないだ部品が出力に届かない入力
    const stopped = wired({
      nodes: {
        head: { unit: 'nn.Linear', inputs: 'x' },
        side: { unit: 'op.Concat', inputs: { xs: ['x', 'pitch'] } },
      },
    })
    expect(unusedInputs(stopped, issues)).toMatchObject([{ name: 'pitch', connected: true }])
    expect(unusedInputs(wired(), [])).toEqual([])
  })

  it('出力の無い定義 (何も作っていない定義など) では選ばない', () => {
    expect(unusedInputs(emptySpec(), [unusedIssue('x')])).toEqual([])
    expect(unusedInputs(wired({ outputs: {} }), [unusedIssue('x'), unusedIssue('pitch')])).toEqual(
      [],
    )
  })

  it('部分モデルの中の入力は, その部分モデルを使っているときだけ選ぶ', () => {
    const issues = [unusedIssue('mask', 'blk')]
    const used = wired({
      nodes: { head: { unit: 'sub.blk', inputs: { h: 'x', mask: 'pitch' } } },
      subgraphs: { blk: INNER },
    })
    expect(unusedInputs(used, issues)).toMatchObject([
      { name: 'mask', sub: 'blk', connected: false },
    ])
    expect(unusedInputs(wired({ subgraphs: { blk: INNER } }), issues)).toEqual([])
  })
})

describe('stillUnused', () => {
  const pitch = { name: 'pitch', sub: null, connected: false, message: '' }
  const joined = wired({
    nodes: { head: { unit: 'op.Concat', inputs: { xs: ['x', 'pitch'] } } },
  })

  it('確認の後の変更が入力に関わらなければ, 前の結果を残す', () => {
    const spec = wired({ name: 'renamed' })
    expect(stillUnused(spec, [pitch])).toEqual([pitch])
    expect(stillUnused(joined, [{ ...pitch, connected: true }])).toHaveLength(1)
  })

  it('確認の後につないだ入力, つなぎを外した入力, 消した入力は除く', () => {
    expect(stillUnused(joined, [pitch])).toEqual([])
    expect(stillUnused(wired(), [{ ...pitch, connected: true }])).toEqual([])
    expect(stillUnused(wired({ inputs: { x: { shape: [4, 16] } } }), [pitch])).toEqual([])
    expect(stillUnused(wired(), [{ ...pitch, sub: 'gone' }])).toEqual([])
  })

  it('確認の後に出力が無くなれば除く', () => {
    expect(stillUnused(wired({ outputs: {} }), [pitch])).toEqual([])
  })
})

describe('withoutUnused', () => {
  const pitch = { name: 'pitch', sub: null, connected: false, message: '' }

  it('知らせてある入力の注意だけを除く', () => {
    const shape = { ...unusedIssue('pitch'), code: 'bad_shape' }
    const issues = [shape, unusedIssue('pitch'), unusedIssue('x')]
    expect(withoutUnused(issues, [pitch], null)).toEqual([shape, unusedIssue('x')])
    expect(withoutUnused(issues, [], null)).toEqual(issues)
  })

  it('部分モデルの編集中は, 編集している部分モデルの入力とみなして見分ける', () => {
    // 部分モデルだけを確かめた結果には, 部分モデルの名前が付かない
    const issues = [unusedIssue('pitch')]
    expect(withoutUnused(issues, [pitch], 'blk')).toEqual(issues)
    expect(withoutUnused(issues, [{ ...pitch, sub: 'blk' }], 'blk')).toEqual([])
    // 本体の結果に入っている部分モデルの中の注意
    expect(withoutUnused([unusedIssue('pitch', 'blk')], [pitch], null)).toHaveLength(1)
    expect(withoutUnused([unusedIssue('pitch', 'blk')], [{ ...pitch, sub: 'blk' }], null)).toEqual(
      [],
    )
  })
})
