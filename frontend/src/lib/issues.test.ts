import { describe, expect, it } from 'vitest'

import type { Issue } from '../api/client'
import { emptySpec } from './graph'
import { isUnstarted, shownIssues } from './issues'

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
