import { describe, expect, it } from 'vitest'

import {
  applyDatasetInputs,
  baseDifference,
  fillableExample,
  pretrainedBodies,
  type DatasetInfo,
} from './dataset'
import { emptySpec, type NodeDef, type Spec, type UnitSpec } from './graph'
import type { InferredShapes } from './subgraph'

/** テスト用の部品の定義 (引数の名前と既定の値, 入力のポートの名前を持つ) */
function unit(name: string, params: Record<string, unknown>, inputs = ['input']): UnitSpec {
  const port = (item: string) => ({
    name: item,
    description: '',
    optional: false,
    variadic: item === 'xs',
  })
  return {
    name,
    category: 'test',
    source: 'test',
    description: '',
    params: Object.entries(params).map(([param, value]) => ({
      name: param,
      kind: 'str',
      default: value,
      required: false,
      description: '',
      minimum: null,
      maximum: null,
      choices: null,
    })),
    inputs: inputs.map(port),
    outputs: [port('output')],
    forward_params: [],
    extra_params: false,
    available: true,
    reason: '',
  }
}

const LAYERED = { model_name: null, revision: 'main', layer: null, pretrained: true }

const units = new Map(
  [
    unit('hf.AudioFeatures', { ...LAYERED, sampling_rate: null }),
    unit('hf.TextFeatures', LAYERED),
    unit('hf.AutoAudioModel', { model_name: null, revision: 'main', pretrained: true }),
    unit('op.Stack', { dim: 0 }, ['xs']),
    unit('op.Scale', { factor: 1 }),
    unit('nn.BatchNorm1d', { num_features: null }),
    unit('nn.Linear', { in_features: null, out_features: null }),
  ].map((item) => [item.name, item]),
)

const REVISION = 'a'.repeat(40)

/** 音声のモデルの途中の層の後ろに, バッチ正規化と全結合の頭を置いた雛形 */
function audioSpec(params: NodeDef['params'] = {}): Spec {
  return {
    ...emptySpec(),
    inputs: { x: { shape: [2, 1, 80000] } },
    nodes: {
      backbone: {
        unit: 'hf.AudioFeatures',
        params: { model_name: 'openai/whisper-base', sampling_rate: 16000, ...params },
        inputs: 'x',
      },
      norm: { unit: 'nn.BatchNorm1d', params: { num_features: 512 }, inputs: 'backbone' },
      head: { unit: 'nn.Linear', params: { in_features: 512, out_features: 2 }, inputs: 'norm' },
    },
    outputs: { logits: 'head' },
  }
}

const AUDIO: DatasetInfo = {
  path: '/data',
  inputs: [{ name: 'x', shape: [2, 1, 80000], dtype: 'float32', dataset_shape: [null, 1, 80000] }],
  task: 'classification',
  outputs: 2,
  base: {
    text: 'openai/whisper-tiny の 3 番目の層の後 (層 3)',
    params: {
      backbone: {
        model_name: 'openai/whisper-tiny',
        revision: REVISION,
        layer: 3,
        sampling_rate: 16000,
      },
    },
  },
}

/** 選んだモデルの特徴の幅が 384 のときの, 形の推定の結果 */
const NARROW: InferredShapes = {
  nodes: {
    backbone: {
      status: 'ok',
      outputs: { output: { kind: 'tensor', shape: [2, 384], dtype: 'float32' } },
    },
  },
}

/** 選んだモデルと層を入れる */
function apply(
  spec: Spec,
  info: DatasetInfo = AUDIO,
  opened: Spec | null = spec,
  inferred: InferredShapes | null = NARROW,
) {
  return applyDatasetInputs(spec, info, units, null, {}, inferred, opened)
}

/** 選んだモデルと層に合わせた文か */
const filledNotes = (notes: string[]) =>
  notes.filter((note) => note.includes('問題の設定で選んだモデルと層に合わせて'))

describe('選んだモデルと層を雛形に入れる', () => {
  it('開いた雛形に名前, リビジョン, 層を入れ, 後ろの幅をその出力に合わせて, 入れたものを知らせる', () => {
    const { spec, notes } = apply(audioSpec())
    expect(spec.nodes.backbone!.params).toEqual({
      model_name: 'openai/whisper-tiny',
      revision: REVISION,
      layer: 3,
      sampling_rate: 16000,
    })
    expect(spec.nodes.norm!.params).toEqual({ num_features: 384 })
    expect(spec.nodes.head!.params).toEqual({ in_features: 384, out_features: 2 })
    // 同じ値だった周波数は知らせない
    expect(filledNotes(notes)).toEqual([
      'backbone の model_name を、問題の設定で選んだモデルと層に合わせて openai/whisper-tiny にしました。',
      `backbone の revision を、問題の設定で選んだモデルと層に合わせて ${REVISION} にしました。`,
      'backbone の layer を、問題の設定で選んだモデルと層に合わせて 3 にしました。',
    ])
    expect(notes).toContain('norm の num_features を、backbone の出力に合わせて 384 にしました。')
    expect(notes.join('\n')).not.toContain('違います')
    expect(baseDifference(spec, AUDIO, units, null)).toBeNull()
  })

  it('記録の無い問題では何も入れず, 何も知らせない', () => {
    const { base: _, ...plain } = AUDIO
    for (const info of [plain, { ...plain, base: null }]) {
      const { spec, notes } = apply(audioSpec(), info)
      expect(spec.nodes).toEqual(audioSpec().nodes)
      expect(notes).toEqual(['head の out_features を 2 にしました。'])
      expect(baseDifference(audioSpec(), info, units, audioSpec())).toBeNull()
      expect(pretrainedBodies(audioSpec(), info, units)).toEqual([])
    }
  })

  it('保存した定義と引き継いだ定義 (雛形から始めていない) の値は変えず, 違いだけを知らせる', () => {
    const { spec, notes } = apply(audioSpec(), AUDIO, null)
    expect(spec.nodes.backbone).toEqual(audioSpec().nodes.backbone)
    expect(filledNotes(notes)).toEqual([])
    expect(notes).toContain(
      '問題の設定で選んだモデルと層は、openai/whisper-tiny の 3 番目の層の後 (層 3) ですが、今の定義とは違います。' +
        '今の定義では、backbone が openai/whisper-base の最後の層を使います。' +
        '選んだモデルと層を使うなら、「調整する」で部品の model_name と layer を直してください。わざと変えたのなら、このままで構いません。',
    )
  })

  it.each([
    ['モデルの名前', { model_name: 'openai/whisper-small' }],
    ['リビジョン', { revision: 'b'.repeat(40) }],
    ['層', { layer: 1 }],
    ['周波数', { sampling_rate: 8000 }],
  ])('雛形を開いた後に%sを変えたノードは, 選んだ値に戻さない', (_name, params) => {
    const { spec, notes } = apply(audioSpec(params), AUDIO, audioSpec())
    expect(spec.nodes.backbone).toEqual(audioSpec(params).nodes.backbone)
    expect(filledNotes(notes)).toEqual([])
  })

  it('他の引数だけを変えたノードには, 変えた値を残して入れる', () => {
    const { spec } = apply(audioSpec({ pretrained: false }), AUDIO, audioSpec())
    expect(spec.nodes.backbone!.params).toMatchObject({ layer: 3, pretrained: false })
  })

  it('記録に層が無ければ (最後の層), 層の引数を書かない', () => {
    const { layer: _, ...values } = AUDIO.base!.params.backbone!
    const info = { ...AUDIO, base: { text: 'openai/whisper-tiny', params: { backbone: values } } }
    const { spec } = apply(audioSpec(), info)
    expect(spec.nodes.backbone!.params).not.toHaveProperty('layer')
    expect(baseDifference(spec, info, units, null)).toBeNull()
  })

  it('部品に無い引数は書かない', () => {
    const { layer: _, ...values } = AUDIO.base!.params.backbone!
    const info = { ...AUDIO, base: { text: 'openai/whisper-tiny', params: { backbone: values } } }
    const plain = audioSpec()
    plain.nodes.backbone = {
      unit: 'hf.AutoAudioModel',
      params: { model_name: 'openai/whisper-base' },
      inputs: 'x',
    }
    expect(apply(plain, info).spec.nodes.backbone!.params).toEqual({
      model_name: 'openai/whisper-tiny',
      revision: REVISION,
    })
  })

  it('層を選べない部品と, 名前の違うノードには何も入れない', () => {
    const plain = audioSpec()
    plain.nodes.backbone = {
      unit: 'hf.AutoAudioModel',
      params: { model_name: 'openai/whisper-base' },
      inputs: 'x',
    }
    expect(apply(plain).spec.nodes.backbone).toEqual(plain.nodes.backbone)
    const { backbone, ...rest } = audioSpec().nodes
    const renamed = { ...audioSpec(), nodes: { ...rest, encoder: backbone! } }
    const applied = apply(renamed)
    expect(applied.spec.nodes.encoder).toEqual(backbone)
    expect(Object.keys(applied.spec.nodes)).not.toContain('backbone')
  })

  it('選んだ層の形が分からなければ, 幅を変えず, 確認していないことを知らせる', () => {
    const failed: InferredShapes = { nodes: { backbone: { status: 'error', outputs: {} } } }
    for (const inferred of [null, failed]) {
      const { spec, notes } = apply(audioSpec(), AUDIO, audioSpec(), inferred)
      expect(spec.nodes.backbone!.params).toMatchObject({ layer: 3 })
      expect(spec.nodes.norm!.params).toEqual({ num_features: 512 })
      expect(notes.join('\n')).toContain(
        'backbone の出力の形が分からないので、後ろの部品の幅 (num_features と in_features) が、選んだ層の特徴の数に合っているかを確認していません。',
      )
    }
    expect(apply(audioSpec()).notes.join('\n')).not.toContain('確認していません')
  })
})

describe('fillableExample', () => {
  it('1 度入れた後に例の値へ書き直したノードには入れず, 元に戻した定義には入れ直す', () => {
    const spec = audioSpec()
    const filled = apply(spec).spec
    expect(fillableExample(null, spec)).toBeNull()
    // 入れる前なら, 他の所を変えていても入れる
    expect(fillableExample({ spec, filled: false }, audioSpec({ layer: 1 }))).toBe(spec)
    // 入れた後に, 本体だけを例の値に書き直した
    const rewritten = {
      ...filled,
      nodes: { ...filled.nodes, backbone: spec.nodes.backbone! },
    }
    expect(fillableExample({ spec, filled: true }, rewritten)).toBeNull()
    expect(fillableExample({ spec, filled: true }, { ...spec, name: '別の名前' })).toBe(spec)
  })
})

describe('前処理をかけた入力と選んだモデルと層', () => {
  /** 番号とマスクを 1 つに重ねて, 文のモデルに渡す雛形 */
  function textSpec(): Spec {
    return {
      ...emptySpec(),
      inputs: {
        input_ids: { shape: [2, 128], dtype: 'int64' },
        attention_mask: { shape: [2, 128], dtype: 'int64' },
      },
      // 読むノードを, 重ねるノードより先に書く
      nodes: {
        backbone: {
          unit: 'hf.TextFeatures',
          params: { model_name: 'bert-base-uncased' },
          inputs: 'text',
        },
        head: {
          unit: 'nn.Linear',
          params: { in_features: 768, out_features: 2 },
          inputs: 'backbone',
        },
        text: {
          unit: 'op.Stack',
          params: { dim: 1 },
          inputs: { xs: ['input_ids', 'attention_mask'] },
        },
      },
      outputs: { logits: 'head' },
    }
  }

  /** tokenizer で番号にした文のデータセット */
  const textInfo = (model: string, base: boolean): DatasetInfo => ({
    path: '/data',
    inputs: [
      {
        name: 'input_ids',
        shape: [2, 128],
        dtype: 'int64',
        dataset_shape: [null, 128],
        tokenizer: { model, revision: REVISION },
      },
      {
        name: 'attention_mask',
        shape: [2, 128],
        dtype: 'int64',
        dataset_shape: [null, 128],
      },
    ],
    task: 'classification',
    outputs: 2,
    base: base
      ? {
          text: 'prajjwal1/bert-tiny の 1 番目の層の後 (層 1)',
          params: { backbone: { model_name: 'prajjwal1/bert-tiny', layer: 1 } },
        }
      : null,
  })

  it('重ねた入力を読むモデルも前処理にそろえ, 層は選んだものにする', () => {
    const { spec, notes } = apply(textSpec(), textInfo('prajjwal1/bert-tiny', true))
    expect(spec.nodes.backbone!.params).toEqual({
      model_name: 'prajjwal1/bert-tiny',
      revision: REVISION,
      layer: 1,
    })
    expect(spec.nodes.head!.params).toEqual({ in_features: 384, out_features: 2 })
    expect(notes).toContain(
      `backbone の revision を、データセットの前処理と同じ ${REVISION} にしました。`,
    )
  })

  it('リビジョンは記録より前処理を優先し, 記録の値を入れたとは知らせない', () => {
    const info = textInfo('prajjwal1/bert-tiny', true)
    info.base!.params.backbone!.revision = 'b'.repeat(40)
    const { spec, notes } = apply(textSpec(), info)
    expect(spec.nodes.backbone!.params).toMatchObject({ revision: REVISION, layer: 1 })
    expect(notes.join('\n')).not.toContain('b'.repeat(40))
  })

  it('記録の無い問題でも, 重ねた入力を読むモデルを前処理にそろえ, 後ろの幅を合わせる', () => {
    const { spec } = apply(textSpec(), textInfo('prajjwal1/bert-tiny', false), null)
    expect(spec.nodes.backbone!.params).toEqual({
      model_name: 'prajjwal1/bert-tiny',
      revision: REVISION,
    })
    expect(spec.nodes.head!.params).toMatchObject({ in_features: 384 })
  })

  it('値を変える部品を通った入力を読むモデルは, 前処理にそろえない', () => {
    const spec = textSpec()
    spec.nodes.text = { unit: 'op.Scale', params: { factor: 2 }, inputs: 'input_ids' }
    const applied = apply(spec, textInfo('prajjwal1/bert-tiny', false), null)
    expect(applied.spec.nodes.backbone).toEqual(spec.nodes.backbone)
  })

  it('別のモデルの前処理をかけたデータセットでは, 層を入れず, 書き出し直す案内を出す', () => {
    const { spec, notes } = apply(textSpec(), textInfo('bert-large-uncased', true))
    expect(spec.nodes.backbone!.params).toEqual({
      model_name: 'bert-large-uncased',
      revision: REVISION,
    })
    expect(notes.join('\n')).toContain(
      'データセットは bert-large-uncased の前処理で書き出してあるので、選んだモデルを使うなら、データの分析の段階で書き出し直してください。',
    )
  })
})

describe('baseDifference', () => {
  it('開いた雛形にまだ入れていなければ, 入れる操作を案内する', () => {
    expect(baseDifference(audioSpec(), AUDIO, units, audioSpec())).toEqual({
      waiting: true,
      text:
        '問題の設定で選んだモデルと層は、openai/whisper-tiny の 3 番目の層の後 (層 3) です。まだ定義に入っていません。' +
        '「データセットと学習のプロジェクト」の「入力と出力を作る」を押すと入ります。',
    })
  })

  it('モデルか層が違えば知らせ, リビジョンだけの違いは知らせない', () => {
    const same = { model_name: 'openai/whisper-tiny', layer: 3 }
    expect(baseDifference(audioSpec(same), AUDIO, units, null)).toBeNull()
    for (const params of [
      { ...same, layer: 2 },
      { ...same, layer: null },
      { ...same, model_name: 'openai/whisper-base' },
    ]) {
      expect(baseDifference(audioSpec(params), AUDIO, units, null)?.waiting).toBe(false)
    }
  })

  it('学習済みの重みを読む部品が無ければ何も出さない', () => {
    expect(baseDifference(emptySpec(), AUDIO, units, null)).toBeNull()
    expect(baseDifference(audioSpec({ pretrained: false }), AUDIO, units, null)).toBeNull()
  })

  it('部分モデルの中の部品とも比べる', () => {
    const inner = (layer: number): Spec => ({
      ...emptySpec(),
      nodes: { body: { unit: 'sub.encoder', inputs: 'x' } },
      subgraphs: {
        encoder: {
          inputs: { x: {} },
          nodes: {
            wave: {
              unit: 'hf.AudioFeatures',
              params: { model_name: 'openai/whisper-tiny', layer },
              inputs: 'x',
            },
          },
          outputs: { out: 'wave' },
        },
      },
    })
    expect(baseDifference(inner(3), AUDIO, units, null)).toBeNull()
    expect(baseDifference(inner(1), AUDIO, units, null)?.text).toContain(
      'encoder.wave が openai/whisper-tiny の層 1 を使います。',
    )
  })
})
