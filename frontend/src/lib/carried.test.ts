import { describe, expect, it, vi } from 'vitest'

import { ApiError, type Api, type CarriedModel, type CheckResult } from '../api/client'
import { carriedText, readCarried, sameModel } from './carried'
import { emptySpec, type Spec, type UnitSpec } from './graph'
import { misfitsOf } from './misfits'

/** 入力と出力が 1 つずつの部品 */
function unit(name: string): [string, UnitSpec] {
  const port = { description: '', optional: false, variadic: false }
  return [
    name,
    {
      name,
      category: '',
      source: '',
      description: '',
      params: [],
      inputs: [{ name: 'input', ...port }],
      outputs: [{ name: 'output', ...port }],
      forward_params: [],
      extra_params: false,
      available: true,
      reason: '',
    },
  ]
}

const units = new Map([unit('nn.Linear'), unit('nn.ReLU')])

/** 全結合を 2 つ重ねた定義 (入力の列の数, 中間の幅, 出す値の数) */
function mlp(columns: number, width: number, outputs: number): Spec {
  return {
    ...emptySpec('mlp'),
    inputs: { x: { shape: [4, columns] } },
    nodes: {
      fc1: {
        unit: 'nn.Linear',
        params: { in_features: columns, out_features: width },
        inputs: 'x',
        ui: { x: columns, y: 0 },
      },
      act: { unit: 'nn.ReLU', inputs: 'fc1' },
      head: {
        unit: 'nn.Linear',
        params: { in_features: width, out_features: outputs },
        inputs: 'act',
      },
    },
    outputs: { y: 'head' },
  }
}

const carried = (spec: Spec | null, reason: string | null = null): CarriedModel => ({
  name: '前の月の解約',
  spec: spec as unknown as CarriedModel['spec'],
  reason,
})

describe('sameModel', () => {
  it('入力と出力の大きさ, 位置, 名前, 鍵の順の違いは同じモデルとみなす', () => {
    const other = { ...mlp(7, 32, 3), name: 'other' }
    expect(sameModel(mlp(6, 32, 2), other, units)).toBe(true)
    const head = other.nodes.head!
    const swapped = {
      ...other,
      nodes: {
        head: {
          inputs: head.inputs,
          params: { out_features: 3, in_features: 32 },
          unit: head.unit,
        },
        act: other.nodes.act!,
        fc1: other.nodes.fc1!,
      },
    } as Spec
    expect(sameModel(mlp(6, 32, 2), swapped, units)).toBe(true)
  })

  it('中間の幅, 部品, つなぎ方の違いは別のモデルとみなす', () => {
    const base = mlp(6, 32, 2)
    expect(sameModel(base, mlp(6, 64, 2), units)).toBe(false)
    const { act: _act, ...rest } = base.nodes
    const without = { ...base, nodes: { ...rest, head: { ...rest.head!, inputs: 'fc1' } } }
    expect(sameModel(base, without, units)).toBe(false)
    expect(sameModel(base, { ...base, outputs: { y: 'act' } }, units)).toBe(false)
  })
})

describe('carriedText', () => {
  it('引き継いだままか, 変わったか, まだ開いていないかを分ける', () => {
    const base = carried(mlp(6, 32, 2))
    expect(carriedText(base, mlp(7, 32, 2), units)).toBe(
      '前の問題「前の月の解約」で選んだモデルの定義を引き継いでいます。',
    )
    expect(carriedText(base, mlp(7, 64, 2), units)).toContain('から変わっています。')
    expect(carriedText(base, emptySpec(), units)).toContain('定義を引き継ぎます。')
  })

  it('引き継いでいなければ理由を出す', () => {
    expect(carriedText(carried(null, '目的変数が前と違うためです。'), mlp(6, 32, 2), units)).toBe(
      '前の問題「前の月の解約」のモデルの定義は引き継いでいません。目的変数が前と違うためです。',
    )
  })
})

describe('readCarried', () => {
  const read = (carriedModel: () => Promise<CarriedModel | null>) =>
    readCarried({ carriedModel: vi.fn(carriedModel) } as unknown as Api, 'a')

  it('頼まれていない問題と保存場所に無い問題は, 何も出さない', async () => {
    const nothing = { carried: null, failure: null }
    expect(await read(() => Promise.resolve(null))).toEqual(nothing)
    expect(await read(() => Promise.reject(new ApiError(404, '無い')))).toEqual(nothing)
  })

  it('読めなければ, 引き継いだかが分からないことを知らせる', async () => {
    const { failure } = await read(() => Promise.reject(new ApiError(422, '壊れています。')))
    expect(failure).toBe('前の問題のモデルの定義を引き継いだかを確認できません。壊れています。')
  })
})

describe('misfitsOf', () => {
  it('確認のエラーと形の推定の失敗を, 直し方の文で並べる', () => {
    const spec = mlp(7, 32, 2)
    const check = {
      issues: [
        { severity: 'error', code: 'x', message: 'つないでください。', node: 'act' },
        { severity: 'error', code: 'x', message: '全体のエラー。', node: null },
        { severity: 'warning', code: 'x', message: '注意。', node: 'fc1' },
      ],
      nodes: {
        fc1: { status: 'error', error: 'RuntimeError: mat1 and mat2 → 7 にしてください。' },
        act: { status: 'error', error: '同じ部品' },
        head: {
          status: 'error',
          error: 'RuntimeError: size (入力された値: xs [4, 7] float32、xs [4, 6] float32)',
        },
      },
      outputs: { y: { kind: 'error', error: '計算できません' } },
    } as unknown as CheckResult
    expect(misfitsOf(check, spec)).toEqual([
      { id: 'act', label: 'act', text: 'つないでください。' },
      { id: null, label: '', text: '全体のエラー。' },
      { id: 'fc1', label: 'fc1', text: '7 にしてください。' },
      {
        id: 'head',
        label: 'head',
        text: 'この部品の計算が失敗します。入る値は xs [4, 7] float32、xs [4, 6] float32 です。',
      },
      { id: 'output:y', label: '出力 y', text: '計算できません' },
    ])
  })
})
