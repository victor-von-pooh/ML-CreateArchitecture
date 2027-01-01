import { describe, expect, it } from 'vitest'

import {
  applyDatasetInputs,
  baseDifference,
  fillableExample,
  pretrainedBodies,
  repeatedStepNotes,
  type DatasetInfo,
} from './dataset'
import { emptySpec, type NodeDef, type Spec, type UnitSpec } from './graph'
import type { InferredShapes } from './subgraph'

/** テスト用の部品の定義 (引数の名前と既定の値, 入出力のポートと, 学習済みの重みを読む引数の名前を持つ) */
function unit(
  name: string,
  params: Record<string, unknown>,
  {
    inputs = ['input'],
    outputs = ['output'],
    weights = [],
  }: { inputs?: string[]; outputs?: string[]; weights?: string[] } = {},
): UnitSpec {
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
    outputs: outputs.map(port),
    weights_params: weights,
    forward_params: [],
    extra_params: false,
    available: true,
    reason: '',
  }
}

const LAYERED = { model_name: null, revision: 'main', layer: null, pretrained: true }

/** 層の特徴と, まとめた特徴を出す部品の出力 */
const FEATURES = { outputs: ['features', 'summary'], weights: ['pretrained'] }

const units = new Map(
  [
    unit('hf.AudioFeatures', { ...LAYERED, sampling_rate: null }, FEATURES),
    unit('hf.ImageFeatures', LAYERED, FEATURES),
    unit('hf.TextFeatures', LAYERED, FEATURES),
    // 層は選べるが, 前処理は部品の中で行わない (今の ML-ModelControl と同じ)
    ...['hf.AutoAudioModel', 'hf.AutoVisionModel'].map((name) =>
      unit(name, LAYERED, { outputs: ['last_hidden_state'], weights: ['pretrained'] }),
    ),
    unit('tv.Model', { name: null, weights: null }, { weights: ['weights'] }),
    unit('op.Stack', { dim: 0 }, { inputs: ['xs'] }),
    unit('op.Scale', { factor: 1 }),
    unit('nn.BatchNorm1d', { num_features: null }),
    unit('nn.Linear', { in_features: null, out_features: null }),
  ].map((item) => [item.name, item]),
)

const REVISION = 'a'.repeat(40)

/** 音声のモデルの途中の層の後ろに, バッチ正規化と全結合の頭を置いたテンプレート */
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
      norm: { unit: 'nn.BatchNorm1d', params: { num_features: 512 }, inputs: 'backbone:summary' },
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
      outputs: { summary: { kind: 'tensor', shape: [2, 384], dtype: 'float32' } },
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

describe('選んだモデルと層をテンプレートに入れる', () => {
  it('開いたテンプレートに名前, リビジョン, 層を入れ, 後ろの幅をその出力に合わせて, 入れたものを知らせる', () => {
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

  it('保存した定義と引き継いだ定義 (テンプレートから始めていない) の値は変えず, 違いだけを知らせる', () => {
    const { spec, notes } = apply(audioSpec(), AUDIO, null)
    expect(spec.nodes.backbone).toEqual(audioSpec().nodes.backbone)
    expect(filledNotes(notes)).toEqual([])
    expect(baseDifference(spec, AUDIO, units, null)).toEqual({
      waiting: false,
      restart: true,
      text:
        '問題の設定で選んだモデルと層は、openai/whisper-tiny の 3 番目の層の後 (層 3) ですが、今の定義とは違います。' +
        '今の定義では、backbone が openai/whisper-base の最後の層を使います。' +
        '選んだモデルと層を使うなら、「調整する」で部品の model_name と layer を直すか、勧めるテンプレートを開き直してください。わざと変えたのなら、このままで構いません。',
    })
  })

  it.each([
    ['モデルの名前', { model_name: 'openai/whisper-small' }],
    ['リビジョン', { revision: 'b'.repeat(40) }],
    ['層', { layer: 1 }],
    ['周波数', { sampling_rate: 8000 }],
  ])('テンプレートを開いた後に%sを変えたノードは, 選んだ値に戻さない', (_name, params) => {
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

  /** テンプレートの本体を, 同じ名前の別の部品に替えた定義 */
  function other(unit: string, params: NodeDef['params']): Spec {
    const spec = audioSpec()
    spec.nodes.backbone = { unit, params, inputs: 'x' }
    return spec
  }

  /** 画像のモデルの記録 (周波数を持たない) */
  const { sampling_rate: _rate, ...IMAGE_VALUES } = AUDIO.base!.params.backbone!

  it.each([
    [
      '前処理を中で行わない部品',
      'hf.AutoVisionModel',
      { model_name: 'facebook/dinov2-small' },
      IMAGE_VALUES,
    ],
    [
      '入れる値の引数 (周波数) を持たない部品',
      'hf.ImageFeatures',
      { model_name: 'facebook/dinov2-small' },
      AUDIO.base!.params.backbone!,
    ],
    [
      'モデルの名前の引数を持たない部品',
      'tv.Model',
      { name: 'resnet18', weights: 'DEFAULT' },
      IMAGE_VALUES,
    ],
  ])(
    '%sには, 記録に層が無くても何も入れず, テンプレートを開き直す案内にする',
    (_name, unit, params, full) => {
      const { layer: _, ...values } = full
      for (const backbone of [full, values]) {
        const info = { ...AUDIO, base: { text: 'openai/whisper-tiny', params: { backbone } } }
        const opened = other(unit, params)
        const { spec, notes } = apply(opened, info)
        expect(spec.nodes.backbone).toEqual(opened.nodes.backbone)
        // 選んだ層を入れない部品は, 後ろの幅を合わせる元にも, 幅を確認していない通知の元にもしない
        expect(pretrainedBodies(spec, info, units)).toEqual([])
        expect(notes.join('\n')).not.toContain('確認していません')
        expect(spec.nodes.norm!.params).toEqual({ num_features: 512 })
        const notice = baseDifference(spec, info, units, opened)
        expect(notice?.waiting).toBe(false)
        expect(notice?.text).toContain(
          '使います。選んだモデルと層を使うなら、勧めるテンプレートを開き直してください。わざと',
        )
        expect(notice?.text).not.toContain('model_name')
      }
    },
  )

  it('名前の違うノードには何も入れない', () => {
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
  /** 番号とマスクを 1 つに重ねて, 文のモデルに渡すテンプレート */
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
          inputs: 'backbone:summary',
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
    const info = textInfo('bert-large-uncased', true)
    const { spec } = apply(textSpec(), info)
    expect(spec.nodes.backbone!.params).toEqual({
      model_name: 'bert-large-uncased',
      revision: REVISION,
    })
    // 書き出し直して作り直すだけでは, 層が最後の層のままになる. 書き出し直す前にテンプレートを開き直しても入らない
    expect(baseDifference(spec, info, units, textSpec())).toMatchObject({
      waiting: false,
      restart: false,
      text: expect.stringContaining(
        'データセットは bert-large-uncased の前処理で書き出してあるので、選んだモデルを使うなら、データの分析の段階で書き出し直してから、勧めるテンプレートを開き直してください。',
      ),
    })
    expect(
      baseDifference(spec, textInfo('prajjwal1/bert-tiny', true), units, textSpec()),
    ).toMatchObject({ waiting: false, restart: true })
  })
})

describe('前処理を中で行う部品と, 前処理をかけた入力', () => {
  const EXTRACTED: DatasetInfo = {
    ...AUDIO,
    inputs: [{ ...AUDIO.inputs[0]!, feature_extractor: { model: 'openai/whisper-base' } }],
  }

  // 名前は ML-EDA の表 (/api/names の steps) から届く. ここでは値がそのまま文に入ることだけを確かめる
  const STEPS = {
    pretrained_feature_extractor: '特徴の手順',
    fix_length: '長さの手順',
    pretrained_image_processor: '画像の手順',
    resize: '大きさの手順',
  }

  it('選んだモデルと層は入れ, 前処理のモデルにはそろえず, 書き出し直す案内を出す', () => {
    const { spec } = apply(audioSpec(), EXTRACTED)
    expect(spec.nodes.backbone!.params).toEqual(AUDIO.base!.params.backbone)
    expect(baseDifference(spec, EXTRACTED, units, null)).toBeNull()
    expect(repeatedStepNotes(spec, EXTRACTED, units, STEPS)).toEqual([
      '入力 x は「特徴の手順」をかけて書き出してありますが、backbone (hf.AudioFeatures) は同じ前処理を中で行います。' +
        '前処理が 2 度かかります。学習が途中で止まるか、違う特徴を読むことがあります。' +
        'データの分析の段階で、「特徴の手順」を「長さの手順」に替え、データセットを書き出し直してください。',
    ])
  })

  it('画像の部品では, 画像の前処理が重なるときだけ知らせる', () => {
    const spec = audioSpec()
    spec.nodes.backbone = { unit: 'hf.ImageFeatures', params: {}, inputs: 'same' }
    spec.nodes.same = { unit: 'nn.Identity', inputs: 'x' }
    expect(repeatedStepNotes(spec, EXTRACTED, units, STEPS)).toEqual([])
    const [item] = AUDIO.inputs
    const image = { ...AUDIO, inputs: [{ ...item!, image_processor: { model: 'some/vit' } }] }
    expect(repeatedStepNotes(spec, image, units, STEPS)).toEqual([
      expect.stringContaining('「画像の手順」を「大きさの手順」に替え'),
    ])
  })

  it('名前の表に無い手順は, 手順の値をそのまま出す', () => {
    expect(repeatedStepNotes(audioSpec(), EXTRACTED, units, {})).toEqual([
      expect.stringContaining('「pretrained_feature_extractor」を「fix_length」に替え'),
    ])
  })

  it('前処理をかけていない入力, 前処理を中で行わない部品, 値を変えた入力では知らせない', () => {
    expect(repeatedStepNotes(audioSpec(), AUDIO, units, STEPS)).toEqual([])
    const spec = audioSpec()
    spec.nodes.backbone!.unit = 'hf.AutoAudioModel'
    expect(repeatedStepNotes(spec, EXTRACTED, units, STEPS)).toEqual([])
    // この部品は, 今までどおり前処理のモデルにそろえる
    expect(pretrainedBodies(spec, EXTRACTED, units)).toEqual(['backbone'])
    const scaled = audioSpec()
    scaled.nodes.backbone!.inputs = 'scale'
    scaled.nodes.scale = { unit: 'op.Scale', params: { factor: 2 }, inputs: 'x' }
    expect(repeatedStepNotes(scaled, EXTRACTED, units, STEPS)).toEqual([])
  })
})

describe('baseDifference', () => {
  it('開いたテンプレートにまだ入れていなければ, 入れる操作を案内する', () => {
    expect(baseDifference(audioSpec(), AUDIO, units, audioSpec())).toEqual({
      waiting: true,
      restart: false,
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

  it('記録に層が無い (最後の層) のに定義が別の層なら, 違いを知らせる', () => {
    const { layer: _, ...values } = AUDIO.base!.params.backbone!
    const info = { ...AUDIO, base: { text: 'openai/whisper-tiny', params: { backbone: values } } }
    const chosen = { model_name: 'openai/whisper-tiny' }
    expect(baseDifference(audioSpec(chosen), info, units, null)).toBeNull()
    expect(baseDifference(audioSpec({ ...chosen, layer: 1 }), info, units, null)?.text).toContain(
      'backbone が openai/whisper-tiny の層 1 を使います。',
    )
  })

  it('モデルの名前を持たない部品の重みとも比べる', () => {
    const spec = (params: NodeDef['params']): Spec => ({
      ...emptySpec(),
      nodes: { body: { unit: 'tv.Model', params, inputs: 'x' } },
    })
    const read = baseDifference(spec({ name: 'resnet18', weights: 'DEFAULT' }), AUDIO, units, null)
    expect(read?.text).toContain('今の定義では、body が別の重み (tv.Model) を使います。')
    // 重みを読まない設定では, 別の重みを使うと言わない
    for (const params of [{ name: 'resnet18' }, { name: 'resnet18', weights: null }]) {
      const { text } = baseDifference(spec(params), AUDIO, units, null)!
      expect(text).not.toContain('別の重み')
      expect(text).toContain(
        '今の定義には、学習済みの重みを読む部品がありません。選んだモデルと層を使うなら、勧めるテンプレートを開き直してください。',
      )
    }
  })

  it('学習済みの重みを読まない定義でも知らせ, 部品を置いていない定義では何も出さない', () => {
    const same = { model_name: 'openai/whisper-tiny', layer: 3, pretrained: false }
    expect(baseDifference(audioSpec(same), AUDIO, units, null)?.text).toContain(
      '学習済みの重みを読む部品がありません',
    )
    expect(baseDifference(emptySpec(), AUDIO, units, null)).toBeNull()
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
