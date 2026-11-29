import { describe, expect, it } from 'vitest'

import type { DatasetInputs } from '../api/client'
import { datasetMismatch } from './datasetMismatch'
import type { Spec } from './graph'

const specOf = (inputs: Spec['inputs']): Spec => ({
  format_version: 1,
  inputs,
  nodes: {},
  outputs: {},
})

const datasetOf = (inputs: DatasetInputs['inputs']): DatasetInputs => ({ path: '/d', inputs })

describe('datasetMismatch', () => {
  const image = datasetOf([
    { name: 'x', shape: [4, 1, 28, 28], dtype: 'float32', dataset_shape: [null, 1, 28, 28] },
  ])

  it('形が違えば, 先頭の決まらない次元をバッチと書いて知らせる', () => {
    const text = datasetMismatch(specOf({ x: { shape: [4, 16] } }), image)
    expect(text).toContain(
      'データセットの入力の形 x [バッチ, 1, 28, 28] と今の定義の入力 x [4, 16] が違います',
    )
  })

  it('先頭以外の決まらない次元は不定と書く', () => {
    const wide = datasetOf([
      { name: 'x', shape: [4, 3, 8], dtype: 'float32', dataset_shape: [null, null, 8] },
    ])
    expect(datasetMismatch(specOf({ x: { shape: [4, 3, 5] } }), wide)).toContain(
      'x [バッチ, 不定, 8] と今の定義の入力 x [4, 3, 5]',
    )
  })

  it('バッチを除いて同じ形なら null', () => {
    expect(datasetMismatch(specOf({ x: { shape: [8, 1, 28, 28] } }), image)).toBeNull()
  })

  it('定義の入力が空なら比べない', () => {
    expect(datasetMismatch(specOf({}), image)).toBeNull()
  })

  it('形の無い入力は比べない', () => {
    expect(datasetMismatch(specOf({ x: {} }), image)).toBeNull()
  })

  it('名前が一部だけ合うとき, 定義に無い名前を違うに数える', () => {
    const two = datasetOf([
      ...image.inputs,
      { name: 'mask', shape: [4, 8], dtype: 'float32', dataset_shape: [null, 8] },
    ])
    const text = datasetMismatch(specOf({ x: { shape: [4, 1, 28, 28] } }), two)
    expect(text).toContain('mask [バッチ, 8] と今の定義の入力 mask 無し')
  })
})
