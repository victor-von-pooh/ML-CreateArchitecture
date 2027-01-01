import { describe, expect, it } from 'vitest'

import { fitBodyWidths } from './bodyWidths'
import { applyDatasetInputs, type DatasetInfo } from './dataset'
import { emptySpec, type Spec, type UnitSpec } from './graph'
import type { InferredShapes } from './subgraph'

/** テスト用の部品の定義 (引数と出力の名前だけを持つ) */
function unit(name: string, params: string[], outputs = ['out']): UnitSpec {
  const port = (item: string) => ({ name: item, description: '', optional: false, variadic: false })
  return {
    name,
    category: 'test',
    source: 'test',
    description: '',
    params: params.map((param) => ({
      name: param,
      kind: 'int',
      default: null,
      required: true,
      description: '',
      minimum: null,
      maximum: null,
      choices: null,
    })),
    inputs: [port('input')],
    outputs: outputs.map(port),
    forward_params: [],
    extra_params: false,
    available: true,
    reason: '',
  }
}

const units = new Map(
  [
    unit('hf.AutoVisionModel', ['model_name'], ['last_hidden_state', 'pooler_output']),
    unit('op.FeatureMean', []),
    unit('op.Mean', ['dim']),
    unit('nn.AdaptiveAvgPool2d', ['output_size']),
    unit('nn.Flatten', ['start_dim']),
    unit('nn.BatchNorm1d', ['num_features']),
    unit('nn.Dropout', ['p']),
    unit('nn.Linear', ['in_features', 'out_features']),
  ].map((item) => [item.name, item]),
)

/** 学習済みの画像のモデルの後ろに, 平均, バッチ正規化, 全結合の頭を置いた定義 (幅は 768) */
function imageSpec(): Spec {
  return {
    ...emptySpec(),
    inputs: { pixel_values: { shape: [2, 3, 224, 224] } },
    nodes: {
      backbone: {
        unit: 'hf.AutoVisionModel',
        params: { model_name: 'google/vit-base-patch16-224' },
        inputs: 'pixel_values',
      },
      pool: { unit: 'op.FeatureMean', params: {}, inputs: 'backbone:last_hidden_state' },
      norm: { unit: 'nn.BatchNorm1d', params: { num_features: 768 }, inputs: 'pool' },
      head: { unit: 'nn.Linear', params: { in_features: 768, out_features: 10 }, inputs: 'norm' },
    },
    outputs: { logits: 'head' },
  }
}

const tensor = (...shape: number[]) => ({ kind: 'tensor', shape, dtype: 'float32' })

/** 幅が 384 のモデルにしたときの形の推定の結果 (バッチ正規化で止まり, 後ろは分からない) */
const NARROW: InferredShapes = {
  nodes: {
    backbone: {
      status: 'ok',
      outputs: { last_hidden_state: tensor(2, 257, 384), pooler_output: tensor(2, 384) },
    },
    pool: { status: 'ok', outputs: { out: tensor(2, 384) } },
    norm: { status: 'error', outputs: {} },
    head: { status: 'skipped', outputs: {} },
  },
}

const NOTES = [
  'norm の num_features を、backbone の出力に合わせて 384 にしました。',
  'head の in_features を、backbone の出力に合わせて 384 にしました。',
]

describe('fitBodyWidths', () => {
  it('形の推定が止まったバッチ正規化の後ろの全結合まで, 学習済みのモデルの出力の幅にする', () => {
    const notes: string[] = []
    const { nodes } = fitBodyWidths(imageSpec(), ['backbone'], NARROW, units, notes)
    expect(nodes.norm!.params).toEqual({ num_features: 384 })
    expect(nodes.head!.params).toEqual({ in_features: 384, out_features: 10 })
    expect(notes).toEqual(NOTES)
  })

  it('学習済みのモデルに直につないだ全結合は, つないだ出力の最後の次元にする', () => {
    const spec = imageSpec()
    spec.nodes = {
      backbone: spec.nodes.backbone!,
      head: { ...spec.nodes.head!, inputs: 'backbone:pooler_output' },
    }
    const { nodes } = fitBodyWidths(spec, ['backbone'], NARROW, units, [])
    expect(nodes.head!.params).toEqual({ in_features: 384, out_features: 10 })
  })

  it('ResNet のように高さと幅のある特徴を出すモデルでは, チャンネルの数にする', () => {
    const inferred: InferredShapes = {
      nodes: {
        backbone: {
          status: 'ok',
          outputs: { last_hidden_state: tensor(2, 512, 7, 7), pooler_output: tensor(2, 512, 1, 1) },
        },
        pool: { status: 'ok', outputs: { out: tensor(2, 512) } },
        norm: { status: 'error', outputs: {} },
      },
    }
    const { nodes } = fitBodyWidths(imageSpec(), ['backbone'], inferred, units, [])
    expect(nodes.norm!.params).toEqual({ num_features: 512 })
    expect(nodes.head!.params).toEqual({ in_features: 512, out_features: 10 })
  })

  it('ResNet 用のつなぎ方で ViT を読むと特徴が 1 個につぶれるので, 全結合を合わせず通知しない', () => {
    const spec = imageSpec()
    spec.nodes = {
      backbone: spec.nodes.backbone!,
      pool: {
        unit: 'nn.AdaptiveAvgPool2d',
        params: { output_size: 1 },
        inputs: 'backbone:last_hidden_state',
      },
      flat: { unit: 'nn.Flatten', params: { start_dim: 1 }, inputs: 'pool' },
      head: { unit: 'nn.Linear', params: { in_features: 2048, out_features: 10 }, inputs: 'flat' },
    }
    const inferred: InferredShapes = {
      nodes: {
        backbone: { status: 'ok', outputs: { last_hidden_state: tensor(2, 197, 768) } },
        pool: { status: 'ok', outputs: { out: tensor(2, 1, 1) } },
        flat: { status: 'ok', outputs: { out: tensor(2, 1) } },
        head: { status: 'error', outputs: {} },
      },
    }
    const notes: string[] = []
    expect(fitBodyWidths(spec, ['backbone'], inferred, units, notes)).toEqual(spec)
    expect(notes).toEqual([])
  })

  it('系列の平均の後ろに ResNet を読むとチャンネルがつぶれるので, 後ろの幅を合わせず通知しない', () => {
    const spec = imageSpec()
    spec.nodes.pool = {
      unit: 'op.Mean',
      params: { dim: 1 },
      inputs: 'backbone:last_hidden_state',
    }
    const inferred: InferredShapes = {
      nodes: {
        backbone: { status: 'ok', outputs: { last_hidden_state: tensor(2, 2048, 7, 7) } },
        pool: { status: 'ok', outputs: { out: tensor(2, 7, 7) } },
        norm: { status: 'error', outputs: {} },
      },
    }
    const notes: string[] = []
    expect(fitBodyWidths(spec, ['backbone'], inferred, units, notes)).toEqual(spec)
    expect(notes).toEqual([])
  })

  it('最初の全結合で止め, その後ろの食い違いは形が分かっても変えず通知しない', () => {
    const spec = imageSpec()
    spec.nodes.head = { ...spec.nodes.head!, params: { in_features: 384, out_features: 384 } }
    spec.nodes.last = {
      unit: 'nn.Linear',
      params: { in_features: 32, out_features: 10 },
      inputs: 'head',
    }
    // 全結合までは幅が合い, その出力の形も分かる
    const inferred: InferredShapes = {
      nodes: {
        ...NARROW.nodes,
        norm: { status: 'ok', outputs: { out: tensor(2, 384) } },
        head: { status: 'ok', outputs: { out: tensor(2, 384) } },
        last: { status: 'error', outputs: {} },
      },
    }
    spec.nodes.norm!.params = { num_features: 384 }
    const notes: string[] = []
    expect(fitBodyWidths(spec, ['backbone'], inferred, units, notes)).toEqual(spec)
    expect(notes).toEqual([])
  })

  it('最初の全結合の後ろの幅は変えない', () => {
    const spec = imageSpec()
    spec.nodes.head = { ...spec.nodes.head!, params: { in_features: 768, out_features: 32 } }
    spec.nodes.last = {
      unit: 'nn.Linear',
      params: { in_features: 32, out_features: 10 },
      inputs: 'head',
    }
    const { nodes } = fitBodyWidths(spec, ['backbone'], NARROW, units, [])
    expect(nodes.head!.params).toEqual({ in_features: 384, out_features: 32 })
    expect(nodes.last!.params).toEqual({ in_features: 32, out_features: 10 })
  })

  it('幅が合っているか, 学習済みのモデルの形が分からなければ何も変えず通知しない', () => {
    const notes: string[] = []
    const fitted = imageSpec()
    fitted.nodes.norm!.params = { num_features: 384 }
    fitted.nodes.head!.params = { in_features: 384, out_features: 10 }
    expect(fitBodyWidths(fitted, ['backbone'], NARROW, units, notes)).toEqual(fitted)
    const failed: InferredShapes = { nodes: { backbone: { status: 'error', outputs: {} } } }
    expect(fitBodyWidths(imageSpec(), ['backbone'], failed, units, notes)).toEqual(imageSpec())
    expect(notes).toEqual([])
  })
})

describe('applyDatasetInputs と形の推定の結果', () => {
  const info: DatasetInfo = {
    path: '/work/dataset',
    inputs: [
      {
        name: 'pixel_values',
        shape: [2, 3, 224, 224],
        dtype: 'float32',
        image_processor: { model: 'facebook/dinov2-small' },
      },
    ],
    outputs: 3,
  }

  it('前処理に合わせて学習済みのモデルを変えたら, 後ろの幅も合わせて通知する', () => {
    const { spec, notes } = applyDatasetInputs(imageSpec(), info, units, null, {}, NARROW)
    expect(spec.nodes.backbone!.params).toEqual({ model_name: 'facebook/dinov2-small' })
    expect(spec.nodes.norm!.params).toEqual({ num_features: 384 })
    expect(spec.nodes.head!.params).toEqual({ in_features: 384, out_features: 3 })
    expect(notes).toEqual(expect.arrayContaining(NOTES))
  })

  it('前処理をかけていない入力では, 形の推定の結果があっても幅を変えない', () => {
    const plain = { ...info, inputs: [{ ...info.inputs[0]!, image_processor: undefined }] }
    const { spec } = applyDatasetInputs(imageSpec(), plain, units, null, {}, NARROW)
    expect(spec.nodes.norm!.params).toEqual({ num_features: 768 })
  })
})
