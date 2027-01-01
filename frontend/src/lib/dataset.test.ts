import { describe, expect, it } from 'vitest'

import {
  applyDatasetInputs as applyWithNames,
  datasetSummary,
  sameDefinition,
  templateValues as valuesWithNames,
  pretrainedTextNote,
  TEXT_HEAD_NOTE,
  textBasedNote,
  tvChannelsNote,
  type DatasetInfo,
  type TemplateMatch,
  type TemplatePlace,
} from './dataset'
import { datasetMismatch } from './datasetMismatch'
import { emptySpec, type Spec, type UnitSpec } from './graph'

/** バックエンドの /api/names が返すタスクの名前 (ML-Quest の表のうちテストで使うもの) */
const TASKS: Readonly<Record<string, string>> = {
  classification: '分類',
  forecasting: '時系列の予測',
  anomaly: '異常の検知',
  uplift: '効果を見積もる (uplift)',
  price: '価格の最適化',
  demand: '需要の予測と発注',
}

/** バックエンドの /api/names が返すテンプレートの引数の名前 (ML-ModelControl の ARG_NAMES のうちテストで使うもの) */
const ARGS: Readonly<Record<string, string>> = {
  features: '学習に使う列の数',
  noise: 'ノイズの幅',
  users: '学習用のユーザーの数',
  items: '学習用のアイテムの数',
  channels: 'チャンネル数',
  classes: 'クラス数',
  points_in: '入力の点の数',
  points_out: '出す点の数',
}

/** 引数の名前の表 (ARGS) を読んだ後の applyDatasetInputs */
function applyDatasetInputs(
  ...[spec, info, units, template = null, names = ARGS]: Parameters<typeof applyWithNames>
): ReturnType<typeof applyWithNames> {
  return applyWithNames(spec, info, units, template, names)
}

/** 引数の名前の表 (ARGS) を読んだ後の templateValues */
function templateValues(
  ...[match, spec, info, names = ARGS]: Parameters<typeof valuesWithNames>
): ReturnType<typeof valuesWithNames> {
  return valuesWithNames(match, spec, info, names)
}

/** バックエンドの /api/names が返す項目の種類の名前 (ML-EDA の表のうちテストで使うもの) */
const ENTRIES: Readonly<Record<string, string>> = {
  image: '画像',
  mask: '領域',
  point_cloud: '点群',
}

/** バックエンドの /api/names が返すデータの種類の名前 (ML-EDA の表のうちテストで使うもの) */
const KINDS: Readonly<Record<string, string>> = {
  reactions: '反応の表',
}

/** テスト用の部品の定義 (引数の名前だけを持つ) */
function unit(name: string, params: string[]): UnitSpec {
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
    inputs: [{ name: 'input', description: '', optional: false, variadic: false }],
    outputs: [{ name: 'out', description: '', optional: false, variadic: false }],
    forward_params: [],
    extra_params: false,
    available: true,
    reason: '',
  }
}

const units = new Map([
  ['nn.Linear', unit('nn.Linear', ['in_features', 'out_features'])],
  ['nn.ReLU', unit('nn.ReLU', [])],
  ['nn.Softplus', unit('nn.Softplus', ['beta', 'threshold'])],
  ['nn.Conv2d', unit('nn.Conv2d', ['in_channels', 'out_channels', 'kernel_size'])],
  ['op.Reshape', unit('op.Reshape', ['shape'])],
  ['nn.Embedding', unit('nn.Embedding', ['num_embeddings', 'embedding_dim'])],
  ['op.CumSum', unit('op.CumSum', ['dim'])],
  ['tv.Model', unit('tv.Model', ['name', 'weights', 'num_classes'])],
  [
    'hf.AutoModel',
    {
      ...unit('hf.AutoModel', ['model_name', 'pretrained', 'revision', 'local_files_only']),
      // revision の既定は部品の定義の値 (main)
      params: unit('hf.AutoModel', [
        'model_name',
        'pretrained',
        'revision',
        'local_files_only',
      ]).params.map((param) => (param.name === 'revision' ? { ...param, default: 'main' } : param)),
      inputs: [
        { name: 'input_ids', description: '', optional: false, variadic: false },
        { name: 'attention_mask', description: '', optional: true, variadic: false },
      ],
      outputs: [{ name: 'pooler_output', description: '', optional: false, variadic: false }],
    },
  ],
])

units.set('nn.Upsample', unit('nn.Upsample', ['size']))

/** 学習済みの音声のモデルの本体 (hf.AutoAudioModel. revision の既定は main) */
units.set('hf.AutoAudioModel', {
  ...unit('hf.AutoAudioModel', ['model_name', 'pretrained', 'revision', 'local_files_only']),
  params: unit('hf.AutoAudioModel', [
    'model_name',
    'pretrained',
    'revision',
    'local_files_only',
  ]).params.map((param) => (param.name === 'revision' ? { ...param, default: 'main' } : param)),
  inputs: [
    { name: 'input_values', description: '', optional: true, variadic: false },
    { name: 'input_features', description: '', optional: true, variadic: false },
    { name: 'attention_mask', description: '', optional: true, variadic: false },
  ],
  outputs: [{ name: 'last_hidden_state', description: '', optional: false, variadic: false }],
})

/** 学習済みのモデルの特徴の抽出で書き出した音声の入力 (ML-EDA の model_inputs. Whisper のメルスペクトログラム) */
const EXTRACTED = [
  {
    name: 'input_features',
    shape: [4, 80, 3000],
    dtype: 'float32',
    feature_extractor: { model: 'openai/whisper-tiny', revision: 'f'.repeat(40) },
  },
]

/** 同梱の例 pretrained_audio_classifier と同じ形の定義 (学習済みの Whisper のエンコーダーの後ろに全結合の頭) */
function audioSpec(model = 'openai/whisper-base'): Spec {
  return {
    ...emptySpec(),
    inputs: { input_features: { shape: [2, 80, 3000] } },
    nodes: {
      backbone: {
        unit: 'hf.AutoAudioModel',
        params: { model_name: model },
        inputs: { input_features: 'input_features' },
      },
      head: {
        unit: 'nn.Linear',
        params: { in_features: 384, out_features: 10 },
        inputs: 'backbone:last_hidden_state',
      },
    },
    outputs: { logits: 'head' },
  }
}

/** 学習済みの音声から文へのモデル (hf.AutoModelForSpeechSeq2Seq. revision の既定は main) */
units.set('hf.AutoModelForSpeechSeq2Seq', {
  ...units.get('hf.AutoAudioModel')!,
  name: 'hf.AutoModelForSpeechSeq2Seq',
  inputs: [
    { name: 'input_features', description: '', optional: true, variadic: false },
    { name: 'decoder_input_ids', description: '', optional: false, variadic: false },
  ],
  outputs: [{ name: 'logits', description: '', optional: false, variadic: false }],
})

/** 同梱の例 pretrained_speech_to_text と同じ形の定義 (学習済みの Whisper をそのまま置く) */
function speechSpec(): Spec {
  return {
    ...emptySpec(),
    inputs: {
      input_features: { shape: [2, 80, 3000] },
      decoder_input_ids: { shape: [2, 16], dtype: 'int64' },
    },
    nodes: {
      whisper: {
        unit: 'hf.AutoModelForSpeechSeq2Seq',
        params: { model_name: 'openai/whisper-tiny' },
        inputs: { input_features: 'input_features', decoder_input_ids: 'decoder_input_ids' },
      },
    },
    outputs: { logits: 'whisper:logits' },
  }
}

/** 音声と正解の文の組のデータセット (ML-EDA の model_inputs. 正解の文は Whisper の tokenizer の番号) */
const SPEECH: DatasetInfo = {
  path: '/data/speech',
  inputs: EXTRACTED,
  task: null,
  target: 'text',
  target_kind: 'text',
  target_tokenizer: { model: 'openai/whisper-tiny', revision: 'f'.repeat(40) },
  outputs: 51865,
}

/** 学習済みのモデルの tokenizer で番号にした文の入力 (ML-EDA の model_inputs の 2 つ) */
const TOKENIZED = [
  {
    name: 'input_ids',
    shape: [4, 64],
    dtype: 'int64',
    tokenizer: { model: 'cl-tohoku/bert-base-japanese-v3', revision: 'abc123' },
  },
  { name: 'attention_mask', shape: [4, 64], dtype: 'int64' },
]

/** 同梱の例 bert_classifier と同じ形の定義 (学習済みの BERT の後ろに全結合の頭) */
function bertSpec(): Spec {
  return {
    ...emptySpec(),
    inputs: {
      input_ids: { shape: [2, 16], dtype: 'int64' },
      attention_mask: { shape: [2, 16], dtype: 'int64', fill: 'ones' },
    },
    nodes: {
      bert: {
        unit: 'hf.AutoModel',
        params: { model_name: 'bert-base-uncased' },
        inputs: { input_ids: 'input_ids', attention_mask: 'attention_mask' },
      },
      head: {
        unit: 'nn.Linear',
        params: { in_features: 768, out_features: 2 },
        inputs: 'bert:pooler_output',
      },
    },
    outputs: { logits: 'head' },
  }
}

/** テンプレートの引数ごとの書き換える場所 (ML-ModelControl の TEMPLATE_ARGS の形) */
type Places = Record<string, TemplatePlace[]>

/** 入力の形の軸の場所 */
function inputAt(owner: string, key: number): TemplatePlace {
  return { kind: 'input', owner, key, scale: 1 }
}

/** ノードの引数の場所 */
function paramAt(owner: string, key: string, scale = 1): TemplatePlace {
  return { kind: 'param', owner, key, scale }
}

/** 場所の今の値 (倍率で割る) */
function readPlace(spec: Spec, place: TemplatePlace): number {
  const key = place.key
  const raw =
    place.kind === 'input'
      ? spec.inputs[place.owner]!.shape![key as number]!
      : place.kind === 'shape'
        ? (spec.nodes[place.owner]!.params!.shape as number[])[key as number]!
        : Array.isArray(key)
          ? (spec.nodes[place.owner]!.params![key[0]] as number[])[key[1]]!
          : (spec.nodes[place.owner]!.params![key as string] as number)
  return raw / place.scale
}

/** ML-ModelControl の adapt_example の代わりに, 引数の全ての場所に値を書いた定義 */
function writePlaces(spec: Spec, places: Places, values: Record<string, number>): Spec {
  const next = structuredClone(spec)
  for (const [arg, value] of Object.entries(values)) {
    for (const place of places[arg]!) {
      const written = value * place.scale
      if (place.kind === 'input') next.inputs[place.owner]!.shape![place.key as number] = written
      else if (place.kind === 'shape') {
        ;(next.nodes[place.owner]!.params!.shape as number[])[place.key as number] = written
      } else if (Array.isArray(place.key)) {
        ;(next.nodes[place.owner]!.params![place.key[0]] as number[])[place.key[1]] = written
      } else next.nodes[place.owner]!.params![place.key as string] = written
    }
  }
  return next
}

/**
 * テンプレートのままの定義として入れた結果 (バックエンドの照らし合わせと書き換えの代わりに,
 * 場所から今の値を読み, データセットから決めた値を書いた定義を渡す)
 */
function viaTemplate(name: string, spec: Spec, places: Places, info: DatasetInfo) {
  const match: TemplateMatch = {
    name,
    args: Object.entries(places).map(([arg, found]) => ({
      name: arg,
      value: readPlace(spec, found[0]!),
      places: found,
    })),
  }
  const { values, notes } = templateValues(match, spec, info)
  const args = match.args
    .filter((arg) => arg.name in values)
    .map((arg) => ({
      name: arg.name,
      before: arg.value,
      after: values[arg.name]!,
      places: arg.places,
    }))
  const applied = applyDatasetInputs(spec, info, units, {
    name,
    spec: writePlaces(spec, places, values),
    args,
    notes,
  })
  return { ...applied, values }
}

/** 7 列の表の 3 クラスの分類 */
const table: DatasetInfo = {
  path: '/data/ds',
  inputs: [{ name: 'features', shape: [4, 7], dtype: 'float32' }],
  task: 'classification',
  target: 'label',
  classes: ['a', 'b', 'c'],
  outputs: 3,
}

describe('applyDatasetInputs', () => {
  it('部品の無い定義に入力と全結合の head を置く', () => {
    const { spec, notes } = applyDatasetInputs(emptySpec(), table, units)
    expect(spec.inputs).toEqual({
      features: { shape: [4, 7], dtype: 'float32', ui: { x: 40, y: 160 } },
    })
    expect(spec.nodes.head).toMatchObject({
      unit: 'nn.Linear',
      params: { in_features: 7, out_features: 3 },
      inputs: 'features',
    })
    expect(spec.outputs).toEqual({ out: 'head' })
    expect(notes.join('\n')).toContain('入力 x の名前を features にしました')
    expect(notes.at(-1)).toBe(
      'このまま保存して学習できます。層を足すときは、「調整する」を開いて左の一覧から部品を置き、features と head の間につなぎます。',
    )
  })

  it('文の入力には head を置かず, 文のテンプレートへ案内する', () => {
    const text: DatasetInfo = {
      ...table,
      inputs: [{ name: 'tokens', shape: [4, 32], dtype: 'int64', vocabulary: 500 }],
    }
    const { spec, notes } = applyDatasetInputs(emptySpec(), text, units)
    expect(spec.nodes).toEqual({})
    expect(spec.outputs).toEqual({})
    expect(notes.at(-1)).toBe(TEXT_HEAD_NOTE)
    expect(notes.join('\n')).not.toContain('このまま保存して学習できます')
  })

  it('自前の語彙の文で作り方が学習済みの重みを元に学ぶなら, tokenizer で書き出し直す案内にして勧める例を添える', () => {
    const text: DatasetInfo = {
      ...table,
      inputs: [{ name: 'tokens', shape: [4, 32], dtype: 'int64', vocabulary: 500 }],
      based: {
        value: 'head',
        label: '学習済みの特徴の上に頭だけ学習',
        text_example: 'bert_classifier',
      },
    }
    const applied = applyDatasetInputs(emptySpec(), text, units)
    expect(applied.spec.nodes).toEqual({})
    expect(applied.backTo).toBe('data')
    expect(applied.notes.at(-1)).toBe(
      '作り方が「学習済みの特徴の上に頭だけ学習」ですが、データセットの文は「語彙の作成とトークン化」で番号にしてあります。学習済みのモデルはこの番号を読めません。データの分析の段階で、文の前処理を「学習済みのモデルの tokenizer でトークン化」に替えて書き出し直してください。書き出し直すと、学習済みのモデルを読むテンプレート bert_classifier を勧めます。',
    )
    const joined = applied.notes.join('\n')
    expect(joined).not.toContain('lstm_classifier')
    expect(joined).not.toContain('まだ最後まで学習できません')
  })

  it('勧める例が無い作り方の文では, 書き出し直す案内だけにする', () => {
    expect(textBasedNote('全体を微調整')).not.toContain('テンプレート')
    expect(textBasedNote('全体を微調整')).toMatch(/書き出し直してください。$/)
  })

  it('tokenizer の文で作り方が学習済みの重みを元に学ぶなら, head を置かず勧める例を開く案内にする', () => {
    const text: DatasetInfo = {
      ...table,
      inputs: TOKENIZED,
      based: { value: 'head', label: '頭だけ学習', text_example: 'bert_classifier' },
    }
    const applied = applyDatasetInputs(emptySpec(), text, units)
    expect(applied.spec.nodes).toEqual({})
    expect(Object.keys(applied.spec.inputs)).toEqual(['input_ids', 'attention_mask'])
    expect(applied.backTo).toBeUndefined()
    expect(applied.notes.at(-1)).toBe(
      '入力は学習済みのモデル cl-tohoku/bert-base-japanese-v3 の tokenizer の番号なので、全結合の head は置いていません。「開く」の同梱の例から bert_classifier を開き、もう一度入力と出力を作ってください。',
    )
    expect(applied.notes.join('\n')).not.toContain('このまま保存して学習できます')
  })

  it('tokenizer の文で勧める例が無ければ, hf の部品を置く案内にする', () => {
    expect(pretrainedTextNote('bert-base-uncased', true, null)).toBe(
      '入力は学習済みのモデル bert-base-uncased の tokenizer の番号なので、全結合の head は置いていません。左の一覧から学習済みのモデルを読む hf の部品を置き、input_ids と attention_mask をつないでください。',
    )
  })

  it('tokenizer の文で作り方が一から学習なら, 作り方を変える案内にする', () => {
    const text: DatasetInfo = { ...table, inputs: TOKENIZED, based: null }
    const applied = applyDatasetInputs(emptySpec(), text, units)
    expect(applied.spec.nodes).toEqual({})
    expect(applied.backTo).toBe('problem')
    expect(applied.notes.at(-1)).toBe(
      '入力は学習済みのモデル cl-tohoku/bert-base-japanese-v3 の tokenizer の番号なので、全結合の head は置いていません。この番号は学習済みのモデルでしか読めません。問題の設定の段階で、作り方を学習済みの重みを元に学ぶもの (頭だけ学習など) に変えてください。',
    )
  })

  it('tokenizer の文を bert_classifier に入れると, 学習済みのモデルの名前とリビジョンを tokenizer にそろえる', () => {
    const text: DatasetInfo = {
      ...table,
      inputs: TOKENIZED,
      based: { value: 'head', label: '頭だけ学習', text_example: 'bert_classifier' },
    }
    const { spec, notes } = applyDatasetInputs(bertSpec(), text, units)
    expect(spec.nodes.bert!.params).toEqual({
      model_name: 'cl-tohoku/bert-base-japanese-v3',
      revision: 'abc123',
    })
    expect(spec.inputs.input_ids!.shape).toEqual([4, 64])
    expect(spec.inputs.attention_mask).toMatchObject({ shape: [4, 64], fill: 'ones' })
    // 出力の大きさはクラスの数
    expect(spec.nodes.head!.params!.out_features).toBe(3)
    expect(notes).toContain(
      'bert の model_name を、データセットの前処理と同じ cl-tohoku/bert-base-japanese-v3 にしました。',
    )
    expect(notes).toContain('bert の revision を、データセットの前処理と同じ abc123 にしました。')
    // tokenizer がリビジョンを持たなければ, 部品に残った別のリビジョンを既定に戻す
    const unpinned: DatasetInfo = {
      ...text,
      inputs: [
        { ...TOKENIZED[0]!, tokenizer: { model: 'cl-tohoku/bert-base-japanese-v3' } },
        TOKENIZED[1]!,
      ],
    }
    const reset = applyDatasetInputs(spec, unpinned, units)
    expect(reset.spec.nodes.bert!.params).toEqual({ model_name: 'cl-tohoku/bert-base-japanese-v3' })
    expect(reset.notes).toContain(
      'データセットの前処理は既定のリビジョンで読んだものなので、bert の revision を既定 (main) に戻しました。',
    )
    // 部品が既定のリビジョンなら書き換えず知らせない
    const kept = applyDatasetInputs(bertSpec(), unpinned, units)
    expect(kept.spec.nodes.bert!.params).toEqual({ model_name: 'cl-tohoku/bert-base-japanese-v3' })
    expect(kept.notes.join('\n')).not.toContain('revision')
    // 同じ名前なら書き換えず知らせない
    const again = applyDatasetInputs(spec, text, units)
    expect(again.notes.join('\n')).not.toContain('model_name')
  })

  it('音声の特徴を pretrained_audio_classifier に入れると, 学習済みのモデルの名前とリビジョンを特徴の抽出にそろえる', () => {
    const audio: DatasetInfo = { ...table, inputs: EXTRACTED }
    const { spec, notes } = applyDatasetInputs(audioSpec(), audio, units)
    expect(spec.nodes.backbone!.params).toEqual({
      model_name: 'openai/whisper-tiny',
      revision: 'f'.repeat(40),
    })
    expect(spec.inputs.input_features!.shape).toEqual([4, 80, 3000])
    expect(notes).toContain(
      'backbone の model_name を、データセットの前処理と同じ openai/whisper-tiny にしました。',
    )
    expect(notes).toContain(
      `backbone の revision を、データセットの前処理と同じ ${'f'.repeat(40)} にしました。`,
    )
    // 特徴の抽出がリビジョンを持たなければ, 部品に残った別のリビジョンを既定に戻す
    const unpinned: DatasetInfo = {
      ...audio,
      inputs: [{ ...EXTRACTED[0]!, feature_extractor: { model: 'openai/whisper-tiny' } }],
    }
    const reset = applyDatasetInputs(spec, unpinned, units)
    expect(reset.spec.nodes.backbone!.params).toEqual({ model_name: 'openai/whisper-tiny' })
    expect(reset.notes).toContain(
      'データセットの前処理は既定のリビジョンで読んだものなので、backbone の revision を既定 (main) に戻しました。',
    )
  })

  it('正解が文のデータセットを pretrained_speech_to_text に入れると, 文を出すノードを tokenizer にそろえ, 教師の並びを残す', () => {
    const { spec, notes } = applyDatasetInputs(speechSpec(), SPEECH, units)
    expect(spec.nodes.whisper!.params).toEqual({
      model_name: 'openai/whisper-tiny',
      revision: 'f'.repeat(40),
    })
    expect(spec.inputs.input_features!.shape).toEqual([4, 80, 3000])
    // 教師の並びはデータセットに無いが, つないでいるので残してバッチをそろえる
    expect(spec.inputs.decoder_input_ids).toEqual({ shape: [4, 16], dtype: 'int64' })
    expect(notes).toContain(
      `whisper の revision を、データセットの前処理と同じ ${'f'.repeat(40)} にしました。`,
    )
    // 語彙の数は学習済みのモデルが決めるので, 引数を手で入れる案内を出さない
    expect(notes).toContain(
      '出力 logits の語彙の数は、学習済みのモデルを読む whisper が決めます。正解の文の語彙の数 51865 と同じかは、問題を選んで保存するときに確かめます。',
    )
    expect(notes.join('\n')).not.toContain('手で入れて')
    expect(datasetSummary(SPEECH, {}, { text: '文' })).toBe(
      'データセットから入れました: 入力 input_features [4, 80, 3000]、正解 text (文)、語彙の数 51865。',
    )

    // 入力の前処理が無くても, 正解の tokenizer で文を出すノードをそろえる
    const textOnly: DatasetInfo = {
      ...SPEECH,
      inputs: [{ name: 'input_features', shape: [4, 80, 3000], dtype: 'float32' }],
    }
    const other = speechSpec()
    other.nodes.whisper!.params = { model_name: 'openai/whisper-base', revision: 'v1' }
    const target = applyDatasetInputs(other, textOnly, units)
    expect(target.spec.nodes.whisper!.params).toEqual({
      model_name: 'openai/whisper-tiny',
      revision: 'f'.repeat(40),
    })
    expect(target.notes).toContain(
      'whisper の model_name を、正解の文の tokenizer と同じ openai/whisper-tiny にしました。',
    )
    // tokenizer がリビジョンを持たなければ, 部品のリビジョンを既定に戻す
    const unpinned = applyDatasetInputs(
      target.spec,
      { ...textOnly, target_tokenizer: { model: 'openai/whisper-tiny' } },
      units,
    )
    expect(unpinned.spec.nodes.whisper!.params).toEqual({ model_name: 'openai/whisper-tiny' })
    expect(unpinned.notes).toContain(
      '正解の文の tokenizer は既定のリビジョンで読んだものなので、whisper の revision を既定 (main) に戻しました。',
    )

    // 入力の前処理と正解の tokenizer が別のモデルなら, 入力の前処理に合わせて知らせる
    const mixed = applyDatasetInputs(
      speechSpec(),
      { ...SPEECH, target_tokenizer: { model: 'openai/whisper-small' } },
      units,
    )
    expect(mixed.spec.nodes.whisper!.params!.model_name).toBe('openai/whisper-tiny')
    expect(mixed.notes).toContain(
      `正解の文の tokenizer (openai/whisper-small) と入力の前処理 (openai/whisper-tiny ${'f'.repeat(40)}) が別のモデルかリビジョンなので、whisper は入力の前処理に合わせました。データの分析の段階で、2 つを同じモデルの同じリビジョンにしてデータセットを書き出し直してください。`,
    )
  })

  it('正解の tokenizer は lengths でない最初の出力のノードにそろえ, 同じモデルの別のリビジョンは書き換えない', () => {
    const spec = speechSpec()
    spec.nodes.size = { unit: 'nn.ReLU', inputs: 'decoder_input_ids' }
    spec.outputs = { lengths: 'size', logits: 'whisper:logits' }
    const textOnly: DatasetInfo = {
      ...SPEECH,
      inputs: [{ name: 'input_features', shape: [4, 80, 3000], dtype: 'float32' }],
    }
    spec.nodes.whisper!.params = { model_name: 'openai/whisper-base' }
    const applied = applyDatasetInputs(spec, textOnly, units)
    expect(applied.spec.nodes.whisper!.params!.model_name).toBe('openai/whisper-tiny')
    // 入力の前処理と同じモデルでもリビジョンが違えば, 入力の前処理に合わせて知らせる
    const revised = applyDatasetInputs(
      speechSpec(),
      { ...SPEECH, target_tokenizer: { model: 'openai/whisper-tiny', revision: 'e'.repeat(40) } },
      units,
    )
    expect(revised.spec.nodes.whisper!.params!.revision).toBe('f'.repeat(40))
    expect(revised.notes.join('\n')).toContain('別のモデルかリビジョンなので')
  })

  it('正解が文で, 最後が全結合の定義は, 出す値の数を語彙の数にする', () => {
    const spec = speechSpec()
    spec.nodes.head = {
      unit: 'nn.Linear',
      params: { in_features: 384, out_features: 10 },
      inputs: 'whisper:logits',
    }
    spec.outputs = { logits: 'head' }
    const applied = applyDatasetInputs(spec, SPEECH, units)
    expect(applied.spec.nodes.head!.params!.out_features).toBe(51865)
    // 文を出すノードでない whisper は, 入力の前処理だけでそろえる
    expect(applied.notes.join('\n')).not.toContain('正解の文の tokenizer と同じ')
  })

  it('作り方が一から学習なら, 今までどおり文のテンプレートへ案内する', () => {
    const text: DatasetInfo = {
      ...table,
      inputs: [{ name: 'tokens', shape: [4, 32], dtype: 'int64', vocabulary: 500 }],
      based: null,
    }
    const applied = applyDatasetInputs(emptySpec(), text, units)
    expect(applied.notes.at(-1)).toBe(TEXT_HEAD_NOTE)
    expect(applied.backTo).toBeUndefined()
  })

  it('head を置かない (部品のある) 定義には, 次にすることの文を出さない', () => {
    const before: Spec = {
      ...emptySpec(),
      inputs: { x: { shape: [8, 16] } },
      nodes: {
        fc: { unit: 'nn.Linear', params: { in_features: 16, out_features: 8 }, inputs: 'x' },
      },
      outputs: { y: 'fc' },
    }
    const { notes } = applyDatasetInputs(before, table, units)
    expect(notes.join('\n')).not.toContain('このまま保存して学習できます')
  })

  it('名前を変えて入力元も書き換え, 最初と最後の大きさを合わせる', () => {
    const before: Spec = {
      ...emptySpec(),
      inputs: { x: { shape: [8, 16], fill: 'ones', ui: { x: 1, y: 2 } } },
      nodes: {
        fc: { unit: 'nn.Linear', params: { in_features: 16, out_features: 8 }, inputs: 'x' },
        act: { unit: 'nn.ReLU', inputs: 'fc' },
        out: { unit: 'nn.Linear', params: { in_features: 8, out_features: 2 }, inputs: 'act' },
      },
      outputs: { logits: 'out' },
    }
    const { spec } = applyDatasetInputs(before, table, units)
    expect(spec.inputs.features).toEqual({
      shape: [4, 7],
      dtype: 'float32',
      fill: 'ones',
      ui: { x: 1, y: 2 },
    })
    expect(spec.nodes.fc!.inputs).toBe('features')
    expect(spec.nodes.fc!.params).toEqual({ in_features: 7, out_features: 8 })
    expect(spec.nodes.out!.params).toEqual({ in_features: 8, out_features: 3 })
  })

  it('つないでいない余分な入力は消し, つないでいるものは残す', () => {
    const before: Spec = {
      ...emptySpec(),
      inputs: { a: { shape: [4, 2] }, b: { shape: [4, 2] }, features: { shape: [4, 1] } },
      nodes: { fc: { unit: 'nn.Linear', params: {}, inputs: 'a' } },
      outputs: { y: 'fc' },
    }
    const { spec, notes } = applyDatasetInputs(before, table, units)
    expect(Object.keys(spec.inputs).sort()).toEqual(['a', 'features'])
    expect(notes.join('\n')).toContain('入力 a はデータセットにありませんが')
  })

  it('出力が複数か, 最後が out_features が無い場合は知らせるだけ', () => {
    const before: Spec = {
      ...emptySpec(),
      nodes: { act: { unit: 'nn.ReLU', inputs: 'x' } },
      outputs: { y: 'act' },
    }
    const { spec, notes } = applyDatasetInputs(before, table, units)
    expect(spec.nodes.act).toEqual({ unit: 'nn.ReLU', inputs: 'features' })
    expect(notes.at(-1)).toContain('出力の大きさ 3 は')
  })

  it('タスクを決めていないデータセットは出力を変えない', () => {
    const { spec, notes } = applyDatasetInputs(
      emptySpec(),
      { ...table, task: null, outputs: null },
      units,
    )
    expect(spec.nodes).toEqual({})
    expect(notes.at(-1)).toContain('タスクを決めていない')
  })
})

describe('applyDatasetInputs (表のテンプレート mlp)', () => {
  // ML-ModelControl の同梱の例 mlp と同じつなぎ方 (本物のファイルは e2e で確かめる)
  const mlp: Spec = {
    ...emptySpec(),
    inputs: { x: { shape: [8, 16] } },
    nodes: {
      fc1: { unit: 'nn.Linear', params: { in_features: 16, out_features: 32 }, inputs: 'x' },
      act: { unit: 'nn.ReLU', inputs: 'fc1' },
      drop: { unit: 'nn.Dropout', params: { p: 0.1 }, inputs: 'act' },
      head: { unit: 'nn.Linear', params: { in_features: 32, out_features: 3 }, inputs: 'drop' },
    },
    outputs: { logits: 'head' },
  }
  const withDropout = new Map([...units, ['nn.Dropout', unit('nn.Dropout', ['p'])]])

  it.each([
    ['分類', { task: 'classification', classes: ['a', 'b'], outputs: 2 }, 2],
    ['回帰', { task: 'regression', classes: null, outputs: 1 }, 1],
  ] as const)(
    '%s の表で fc1 の in_features と head の out_features を合わせる',
    (_, task, size) => {
      const info: DatasetInfo = {
        path: '/data/ds',
        inputs: [{ name: 'x', shape: [4, 5], dtype: 'float32' }],
        target: 'y',
        ...task,
        classes: task.classes ? [...task.classes] : null,
      }
      const { spec } = applyDatasetInputs(mlp, info, withDropout)
      expect(spec.inputs.x!.shape).toEqual([4, 5])
      expect(spec.nodes.fc1!.params).toEqual({ in_features: 5, out_features: 32 })
      expect(spec.nodes.head!.params).toEqual({ in_features: 32, out_features: size })
      expect(spec.nodes.drop!.params).toEqual({ p: 0.1 })
    },
  )
})

describe('applyDatasetInputs (文の語彙)', () => {
  it('入力に直につながる埋め込みの num_embeddings を語彙の大きさにする', () => {
    const text: DatasetInfo = {
      path: '/data/text',
      inputs: [{ name: 'x', shape: [4, 16], dtype: 'int64', vocabulary: 21 }],
      task: 'classification',
      target: 'label',
      classes: ['neg', 'pos'],
      outputs: 2,
    }
    const before: Spec = {
      ...emptySpec(),
      inputs: { ids: { shape: [4, 12], dtype: 'int64' } },
      nodes: {
        emb: {
          unit: 'nn.Embedding',
          params: { num_embeddings: 100, embedding_dim: 8 },
          inputs: 'ids',
        },
        head: { unit: 'nn.Linear', params: { in_features: 8, out_features: 5 }, inputs: 'emb' },
      },
      outputs: { logits: 'head' },
    }
    const { spec, notes } = applyDatasetInputs(before, text, units)
    expect(spec.inputs.x?.shape).toEqual([4, 16])
    expect(spec.nodes.emb?.params).toEqual({ num_embeddings: 21, embedding_dim: 8 })
    expect(spec.nodes.head?.params?.out_features).toBe(2)
    expect(notes).toContain('emb の num_embeddings を 21 にしました。')

    // 語彙の大きさが無ければ埋め込みは変えない
    const { spec: kept } = applyDatasetInputs(
      before,
      { ...text, inputs: [{ name: 'x', shape: [4, 16], dtype: 'int64' }] },
      units,
    )
    expect(kept.nodes.emb?.params?.num_embeddings).toBe(100)
  })
})

describe('datasetSummary', () => {
  it('入力の形, タスク, クラスの数, 出す値の数を並べる', () => {
    expect(datasetSummary(table, TASKS)).toBe(
      'データセットから入れました: 入力 features [4, 7]、タスク 分類、目的変数 label、クラス 3、出力の値の数 3。',
    )
  })
})

describe('applyDatasetInputs (名前の重なり)', () => {
  it('ノードと同じ名前の入力は作らず, 何も変えない', () => {
    const before: Spec = {
      ...emptySpec(),
      nodes: { features: { unit: 'nn.ReLU', inputs: 'x' } },
      outputs: { y: 'features' },
    }
    const { spec, notes } = applyDatasetInputs(before, table, units)
    expect(spec).toBe(before)
    expect(notes[0]).toContain('ノード features')
  })
})

/** 画像と領域のファイルの組 (大きさの混ざる灰色の画像. 背景を含む 3 クラス) */
const masks: DatasetInfo = {
  path: '/data/masks',
  inputs: [
    { name: 'image', shape: [4, 1, 4, 4], dtype: 'float32', dataset_shape: [null, 1, null, null] },
  ],
  task: null,
  target: 'mask',
  classes: ['background', 'circle', 'square'],
  target_kind: 'mask',
  outputs: 3,
}

/** 撮影と点群のファイルの組 (入力 512 点, 出す点 1024) */
const clouds: DatasetInfo = {
  path: '/data/clouds',
  inputs: [
    { name: 'capture', shape: [4, 512, 3], dtype: 'float32', dataset_shape: [null, 512, 3] },
  ],
  task: null,
  target: 'cloud',
  classes: null,
  target_kind: 'point_cloud',
  outputs: 1024,
}

describe('applyDatasetInputs (ファイルの組)', () => {
  it('畳み込みの in_channels と head の out_channels を合わせ, 決まらない大きさは定義のまま', () => {
    const before: Spec = {
      ...emptySpec(),
      inputs: { image: { shape: [4, 3, 32, 32] } },
      nodes: {
        enc: {
          unit: 'nn.Conv2d',
          params: { in_channels: 3, out_channels: 16, kernel_size: 3 },
          inputs: 'image',
        },
        head: {
          unit: 'nn.Conv2d',
          params: { in_channels: 16, out_channels: 2, kernel_size: 1 },
          inputs: 'enc',
        },
      },
      outputs: { logits: 'head' },
    }
    const { spec, notes } = applyDatasetInputs(before, masks, units)
    expect(spec.inputs.image!.shape).toEqual([4, 1, 32, 32])
    expect(spec.nodes.enc!.params).toEqual({ in_channels: 1, out_channels: 16, kernel_size: 3 })
    expect(spec.nodes.head!.params).toEqual({ in_channels: 16, out_channels: 3, kernel_size: 1 })
    expect(notes.join('\n')).toContain('定義の値のまま')
    expect(notes.at(-1)).toBe('head の out_channels を 3 にしました。')
  })

  it('最後の op.Reshape の点の数と, その前の out_features を出す点の数にする', () => {
    const before: Spec = {
      ...emptySpec(),
      inputs: { observed: { shape: [4, 256, 3] } },
      nodes: {
        encode: {
          unit: 'nn.Linear',
          params: { in_features: 3, out_features: 8 },
          inputs: 'observed',
        },
        decode: {
          unit: 'nn.Linear',
          params: { in_features: 8, out_features: 768 },
          inputs: 'encode',
        },
        cloud: { unit: 'op.Reshape', params: { shape: [256, 3] }, inputs: 'decode' },
      },
      outputs: { cloud: 'cloud' },
    }
    const { spec, notes } = applyDatasetInputs(before, clouds, units)
    expect(Object.keys(spec.inputs)).toEqual(['capture'])
    expect(spec.inputs.capture!.shape).toEqual([4, 512, 3])
    expect(spec.nodes.encode!.inputs).toBe('capture')
    expect(spec.nodes.encode!.params).toEqual({ in_features: 3, out_features: 8 })
    expect(spec.nodes.decode!.params).toEqual({ in_features: 8, out_features: 3072 })
    expect(spec.nodes.cloud!.params).toEqual({ shape: [1024, 3] })
    expect(notes.at(-1)).toBe(
      'decode の out_features を 3072、cloud の shape を [1024, 3] にしました。',
    )
  })

  it('点群で最後が点ごとの全結合なら, 点の数を値の数に入れず知らせる', () => {
    const before: Spec = {
      ...emptySpec(),
      inputs: { observed: { shape: [4, 512, 3] } },
      nodes: {
        dec: {
          unit: 'nn.Linear',
          params: { in_features: 3, out_features: 3 },
          inputs: 'observed',
        },
      },
      outputs: { cloud: 'dec' },
    }
    const { spec, notes } = applyDatasetInputs(before, clouds, units)
    expect(spec.nodes.dec!.params).toEqual({ in_features: 3, out_features: 3 })
    expect(notes.at(-1)).toContain('正解の点の数 1024')
  })

  it('正解の種類と項目の名前を知らせる', () => {
    expect(datasetSummary(masks, TASKS, ENTRIES)).toBe(
      'データセットから入れました: 入力 image [4, 1, ?, ?]、正解 mask (領域)、クラス 3、出力の値の数 3。',
    )
  })
})

describe('applyDatasetInputs (表の生成)', () => {
  /** 同梱の例 diffusion_denoiser の形 (雑音を加えた行 x と時刻 t から雑音を当てる) */
  const denoiser: Spec = {
    ...emptySpec(),
    inputs: {
      x: { shape: [8, 16], ui: { x: 0, y: 60 } },
      t: { shape: [8], dtype: 'int64', fill: 'arange', ui: { x: 0, y: 260 } },
    },
    nodes: {
      t_fc: { unit: 'nn.Linear', params: { in_features: 32, out_features: 32 }, inputs: 't' },
      x_fc: { unit: 'nn.Linear', params: { in_features: 16, out_features: 32 }, inputs: 'x' },
      head: { unit: 'nn.Linear', params: { in_features: 32, out_features: 16 }, inputs: 'x_fc' },
    },
    outputs: { noise: 'head' },
  }
  /** 列の数 5 (数の列 3, 値の種類 3 と 2 の種類の列) の符号化した行の幅 8 */
  const generated: DatasetInfo = {
    path: '/data/ds',
    inputs: [{ name: 'x', shape: [4, 8], dtype: 'float32', dataset_shape: [null, 8] }],
    task: null,
    outputs: 8,
    table: { width: 8, numbers: 3, categories: 2, values: 5, columns: 5, problem: '顧客の表' },
  }

  it('入力と出力の幅を符号化した行の幅にし, 決め方を初めに知らせる', () => {
    const { spec, notes } = applyDatasetInputs(denoiser, generated, units)
    expect(spec.inputs.x).toMatchObject({ shape: [4, 8], dtype: 'float32' })
    expect(spec.inputs.t).toMatchObject({ shape: [4], dtype: 'int64', fill: 'arange' })
    expect(spec.nodes.x_fc!.params).toMatchObject({ in_features: 8, out_features: 32 })
    expect(spec.nodes.head!.params).toMatchObject({ in_features: 32, out_features: 8 })
    expect(spec.nodes.t_fc!.params).toMatchObject({ in_features: 32 })
    expect(notes[0]).toBe(
      '問題 顧客の表 は表の生成なので、入力と出力の幅を、エンコード後の列数 8 にしました ' +
        '(数値の項目 3 は 1 列ずつ、カテゴリの項目 2 は取りうる値の数の合計で 5 列。項目の数 5 ではありません)。',
    )
    expect(notes).toContain(
      '入力 t はデータセットにありませんが、つないでいるので残しました。' +
        '最初の次元 (バッチ) は例の大きさ 4 にしました ([4])。',
    )
    expect(notes).toContain('head の out_features を 8 にしました。')
  })

  it('テンプレート diffusion_denoiser のままなら, 書き換えたテンプレートに入れて今と同じ定義にする', () => {
    const places: Places = {
      features: [inputAt('x', 1), paramAt('x_fc', 'in_features'), paramAt('head', 'out_features')],
    }
    const { spec, notes, values } = viaTemplate('diffusion_denoiser', denoiser, places, generated)
    expect(values).toEqual({ features: 8 })
    expect(spec).toEqual(applyDatasetInputs(denoiser, generated, units).spec)
    expect(notes[0]).toContain('問題 顧客の表 は表の生成なので')
    expect(notes).toContain(
      '定義がテンプレート diffusion_denoiser のままなので、データに合わせる引数をテンプレートの書き換え ' +
        '(adapt_example) で書き換えました。関わるノードの引数と入力の形をそろえています。',
    )
    expect(notes.at(-1)).toBe(
      'テンプレートの引数 features (学習に使う列の数) を 16 から 8 にしました ' +
        '(入力 x の形の 2 番目、x_fc の in_features、head の out_features)。',
    )
    expect(notes.join('\n')).not.toContain('head の out_features を 8 にしました')
  })

  it('最初の次元が入力ごとに違えば, 残す入力の形を変えない', () => {
    const fixed: Spec = {
      ...denoiser,
      inputs: { ...denoiser.inputs, t: { ...denoiser.inputs.t!, shape: [10] } },
    }
    const { spec, notes } = applyDatasetInputs(fixed, generated, units)
    expect(spec.inputs.t!.shape).toEqual([10])
    expect(notes).toContain('入力 t はデータセットにありませんが、つないでいるので残しました。')
  })

  it('データセットの入力と同じ名前の入力が無ければ, 残す入力の形を変えない', () => {
    const other: Spec = {
      ...denoiser,
      inputs: {
        a: { shape: [8, 16] },
        t: denoiser.inputs.t!,
      },
      nodes: {
        ...denoiser.nodes,
        a_fc: { unit: 'nn.Linear', params: { in_features: 16, out_features: 32 }, inputs: 'a' },
      },
    }
    const { spec } = applyDatasetInputs(other, generated, units)
    expect(spec.inputs.a!.shape).toEqual([8, 16])
    expect(spec.inputs.t!.shape).toEqual([8])
  })

  it('0 次元の値は数えず, 形も変えない', () => {
    const scalar: Spec = {
      ...denoiser,
      inputs: { ...denoiser.inputs, s: { shape: [] } },
      nodes: {
        ...denoiser.nodes,
        s_fc: { unit: 'nn.Linear', params: { in_features: 1, out_features: 1 }, inputs: 's' },
      },
    }
    const { spec } = applyDatasetInputs(scalar, generated, units)
    expect(spec.inputs.s!.shape).toEqual([])
    expect(spec.inputs.t!.shape).toEqual([4])

    // 0 次元の値だけの定義はそろえない
    const only: Spec = {
      ...scalar,
      inputs: { x: { shape: [] }, s: { shape: [] } },
    }
    const { spec: kept } = applyDatasetInputs(only, generated, units)
    expect(kept.inputs.s!.shape).toEqual([])
  })

  it('データセットの入力どうしで最初の次元が違えば, 残す入力の形を変えない', () => {
    const pair: Spec = {
      ...denoiser,
      inputs: { ...denoiser.inputs, y: { shape: [8, 16] } },
    }
    const mixed: DatasetInfo = {
      ...generated,
      inputs: [
        { name: 'x', shape: [4, 8], dtype: 'float32' },
        { name: 'y', shape: [2, 8], dtype: 'float32' },
      ],
    }
    const { spec } = applyDatasetInputs(pair, mixed, units)
    expect(spec.inputs.t!.shape).toEqual([8])
  })

  it('名前を変えた後の入力で照らす (1 つずつの入力は名前を変えて形を入れ, 残す入力は無い)', () => {
    const single: Spec = {
      ...emptySpec(),
      inputs: { a: { shape: [8, 16] } },
      nodes: {
        fc: { unit: 'nn.Linear', params: { in_features: 16, out_features: 8 }, inputs: 'a' },
      },
      outputs: { out: 'fc' },
    }
    const { spec, notes } = applyDatasetInputs(single, generated, units)
    expect(Object.keys(spec.inputs)).toEqual(['x'])
    expect(spec.inputs.x!.shape).toEqual([4, 8])
    expect(notes).toContain('入力 a の名前を x にしました。')
    expect(notes.join('\n')).not.toContain('残し')
  })

  it('表の生成でなければ決め方を知らせない', () => {
    const { notes } = applyDatasetInputs(denoiser, { ...generated, table: null }, units)
    expect(notes.join('\n')).not.toContain('1 行の長さ')
  })
})

describe('applyDatasetInputs (並べる)', () => {
  /** 同梱の例 two_tower_retrieval の入力と 1 段目の全結合 (ユーザー 12 人, 品物 20) */
  const tower: Spec = {
    ...emptySpec(),
    inputs: {
      user: { shape: [8, 12], ui: { x: 0, y: 60 } },
      item: { shape: [8, 20], ui: { x: 0, y: 300 } },
    },
    nodes: {
      user_fc1: {
        unit: 'nn.Linear',
        params: { in_features: 12, out_features: 32 },
        inputs: 'user',
      },
      item_fc1: {
        unit: 'nn.Linear',
        params: { in_features: 20, out_features: 32 },
        inputs: 'item',
      },
    },
    outputs: { user_embedding: 'user_fc1', item_embedding: 'item_fc1' },
  }
  /** 学習用のユーザー 6 人と品物 4 つ (学習のプロジェクトの学習の設定の割合で分けた) */
  const reactions: DatasetInfo = {
    path: '/proj/data/reactions.csv',
    inputs: [
      { name: 'user', shape: [4, 6], dtype: 'float32', dataset_shape: [null, 6] },
      { name: 'item', shape: [4, 4], dtype: 'float32', dataset_shape: [null, 4] },
    ],
    outputs: null,
    rank: {
      users: 6,
      items: 4,
      rows: { train: 31, valid: 4, test: 4 },
      valid: 0.1,
      test: 0.1,
      notes: ['反応の強さ (qty) が 0 以下か数でない 1 行を除きました'],
      problem: '会員の品',
    },
  }

  it('入力 user と item の大きさを学習用のユーザーと品物の数にし, 決め方を初めに知らせる', () => {
    const { spec, notes } = applyDatasetInputs(tower, reactions, units)
    expect(spec.inputs.user).toMatchObject({ shape: [4, 6], dtype: 'float32' })
    expect(spec.inputs.item).toMatchObject({ shape: [4, 4], dtype: 'float32' })
    expect(spec.nodes.user_fc1!.params).toMatchObject({ in_features: 6, out_features: 32 })
    expect(spec.nodes.item_fc1!.params).toMatchObject({ in_features: 4, out_features: 32 })
    expect(notes[0]).toBe(
      '問題 会員の品 はランキングなので、入力 user の大きさを学習用のユーザーの数 6 に、' +
        'item の大きさを学習用のアイテムの数 4 にしました (時刻の順に分けた学習用の反応は 31 行。' +
        '分ける割合は学習のプロジェクトの設定にある、検証用 0.1 とテスト用 0.1。' +
        '検証用とテスト用にだけ出るユーザーとアイテムは数えません)。',
    )
    expect(notes[1]).toBe('反応の強さ (qty) が 0 以下か数でない 1 行を除きました')
    expect(notes).toContain(
      '出力 score はユーザーとアイテムの全ての組の点数の表なので、出力の大きさは変えていません。',
    )
    expect(datasetSummary(reactions, TASKS, {}, KINDS)).toBe(
      '反応の表から入れました: 入力 user [4, 6]、item [4, 4]。',
    )
    // 名前の表を読む前は, データの種類のキーのまま出す
    expect(datasetSummary(reactions, TASKS)).toBe(
      'reactionsから入れました: 入力 user [4, 6]、item [4, 4]。',
    )
  })

  it('テンプレート two_tower_retrieval のままなら, 書き換えたテンプレートに入れて今と同じ定義にする', () => {
    const places: Places = {
      users: [inputAt('user', 1), paramAt('user_fc1', 'in_features')],
      items: [inputAt('item', 1), paramAt('item_fc1', 'in_features')],
    }
    const { spec, notes, values } = viaTemplate('two_tower_retrieval', tower, places, reactions)
    expect(values).toEqual({ users: 6, items: 4 })
    expect(spec).toEqual(applyDatasetInputs(tower, reactions, units).spec)
    expect(notes[1]).toBe('反応の強さ (qty) が 0 以下か数でない 1 行を除きました')
    expect(notes).toContain(
      'テンプレートの引数 users (学習用のユーザーの数) を 12 から 6 にしました (入力 user の形の 2 番目、user_fc1 の in_features)。',
    )
    expect(notes.at(-1)).toBe(
      '出力 score はユーザーとアイテムの全ての組の点数の表なので、出力の大きさは変えていません。',
    )
  })

  it('config に割合が無ければ既定の割合と知らせる', () => {
    const rank = { ...reactions.rank!, valid: null, test: null, problem: null }
    const { notes } = applyDatasetInputs(tower, { ...reactions, rank }, units)
    expect(notes[0]).toContain('ランキングの問題なので')
    expect(notes[0]).toContain('分ける割合は学習のスクリプトの既定。')
  })
})

describe('applyDatasetInputs (まとめる)', () => {
  /** 同梱の例 contrastive_encoder の入力と 1 段目の全結合 (16 列) */
  const encoder: Spec = {
    ...emptySpec(),
    inputs: { x: { shape: [8, 16], ui: { x: 0, y: 100 } } },
    nodes: {
      fc1: { unit: 'nn.Linear', params: { in_features: 16, out_features: 32 }, inputs: 'x' },
      fc2: { unit: 'nn.Linear', params: { in_features: 32, out_features: 16 }, inputs: 'fc1' },
    },
    outputs: { embedding: 'fc2', similarity: 'fc2' },
  }
  /** 数の列 2 つと, 地域の 3 つと欠損の分類の列 1 つのクラスタリングする表 */
  const customers: DatasetInfo = {
    path: '/proj/data/customers.csv',
    inputs: [{ name: 'x', shape: [4, 6], dtype: 'float32', dataset_shape: [null, 6] }],
    outputs: null,
    group: { width: 6, numbers: 2, categories: 1, values: 4, columns: 3, problem: '顧客の群' },
  }

  it('入力 x の幅を符号化した行の幅にし, 決め方を初めに知らせ, 出力は変えない', () => {
    const { spec, notes } = applyDatasetInputs(encoder, customers, units)
    expect(spec.inputs.x).toMatchObject({ shape: [4, 6], dtype: 'float32' })
    expect(spec.nodes.fc1!.params).toMatchObject({ in_features: 6, out_features: 32 })
    expect(spec.nodes.fc2!.params).toMatchObject({ in_features: 32, out_features: 16 })
    expect(notes[0]).toBe(
      '問題 顧客の群 はクラスタリングなので、入力 x の幅を、エンコード後の列数 6 にしました ' +
        '(数値の列 2 は 1 列ずつ、カテゴリの列 1 は取りうる値の数の合計で 4 列。クラスタリングする列の数 3 ではありません)。',
    )
    expect(notes.at(-1)).toContain('出力の大きさは変えていません')
    expect(datasetSummary(customers, TASKS)).toBe(
      'クラスタリングする表から入れました: 入力 x [4, 6]。',
    )
  })

  it('テンプレート contrastive_encoder のままなら, features を符号化した行の幅にして今と同じ定義にする', () => {
    const places: Places = { features: [inputAt('x', 1), paramAt('fc1', 'in_features')] }
    const { spec, notes, values } = viaTemplate('contrastive_encoder', encoder, places, customers)
    expect(values).toEqual({ features: 6 })
    expect(spec).toEqual(applyDatasetInputs(encoder, customers, units).spec)
    expect(notes[0]).toContain('はクラスタリングなので')
    expect(notes).toContain(
      'テンプレートの引数 features (学習に使う列の数) を 16 から 6 にしました (入力 x の形の 2 番目、fc1 の in_features)。',
    )
    expect(notes.at(-1)).toContain('similarity は行どうしの類似度の表なので')
  })
})

describe('applyDatasetInputs (異常の検知)', () => {
  /** 同梱の例 tabular_autoencoder の形 (16 列を縮めた幅 4 を通して戻す) */
  const autoencoder: Spec = {
    ...emptySpec(),
    inputs: { x: { shape: [8, 16] } },
    nodes: {
      enc1: { unit: 'nn.Linear', params: { in_features: 16, out_features: 8 }, inputs: 'x' },
      enc2: { unit: 'nn.Linear', params: { in_features: 8, out_features: 4 }, inputs: 'enc1' },
      dec1: { unit: 'nn.Linear', params: { in_features: 4, out_features: 8 }, inputs: 'enc2' },
      dec2: { unit: 'nn.Linear', params: { in_features: 8, out_features: 16 }, inputs: 'dec1' },
    },
    outputs: { recon: 'dec2' },
  }
  /** 学習に使う 3 列と, 異常の行にだけ目印のある正解の列の表 */
  const readings: DatasetInfo = {
    path: '/data/readings',
    inputs: [{ name: 'x', shape: [4, 3], dtype: 'float32', dataset_shape: [null, 3] }],
    task: 'anomaly',
    target: 'is_anomaly',
    classes: null,
    outputs: 3,
    anomaly: { columns: 3, target: 'is_anomaly', score: 'autoencoder', problem: '機械の異常' },
  }

  it('入力と出力の幅を学習に使う列の数にし, 縮めた幅は変えず, 決め方を初めに知らせる', () => {
    const { spec, notes } = applyDatasetInputs(autoencoder, readings, units)
    expect(spec.inputs.x!.shape).toEqual([4, 3])
    expect(spec.nodes.enc1!.params).toEqual({ in_features: 3, out_features: 8 })
    expect(spec.nodes.dec2!.params).toEqual({ in_features: 8, out_features: 3 })
    expect(spec.nodes.enc2!.params).toEqual({ in_features: 8, out_features: 4 })
    expect(spec.nodes.dec1!.params).toEqual({ in_features: 4, out_features: 8 })
    expect(notes[0]).toBe(
      '問題 機械の異常 は異常の検知 (オートエンコーダー)なので、入力と出力の幅を、学習に使う列の数 3 にしました ' +
        '(オートエンコーダーは入力を作り直すので、出力を入力と同じ幅にします。正解ラベルの列 is_anomaly は数えません)。',
    )
    expect(notes).toContain('dec2 の out_features を 3 にしました。')
    expect(datasetSummary(readings, TASKS)).toBe(
      'データセットから入れました: 入力 x [4, 3]、タスク 異常の検知、目的変数 is_anomaly、出力の値の数 3。',
    )
  })

  it('テンプレート tabular_autoencoder のままなら, 縮めた幅は渡さずに今と同じ定義にする', () => {
    const places: Places = {
      features: [inputAt('x', 1), paramAt('enc1', 'in_features'), paramAt('dec2', 'out_features')],
      bottleneck: [paramAt('enc2', 'out_features'), paramAt('dec1', 'in_features')],
    }
    const { spec, notes, values } = viaTemplate(
      'tabular_autoencoder',
      autoencoder,
      places,
      readings,
    )
    expect(values).toEqual({ features: 3 })
    expect(spec).toEqual(applyDatasetInputs(autoencoder, readings, units).spec)
    expect(notes.at(-1)).toBe(
      'テンプレートの引数 features (学習に使う列の数) を 16 から 3 にしました ' +
        '(入力 x の形の 2 番目、enc1 の in_features、dec2 の out_features)。',
    )
  })

  it('正解の無い表で問題の設定を渡さなければ, データセットから決めたと知らせる', () => {
    const plain: DatasetInfo = {
      ...readings,
      target: null,
      anomaly: { columns: 3, target: null, score: null, problem: null },
    }
    const { spec, notes } = applyDatasetInputs(autoencoder, plain, units)
    expect(spec.nodes.dec2!.params).toMatchObject({ out_features: 3 })
    expect(notes[0]).toBe(
      '異常の検知のデータセットなので、入力と出力の幅を、学習に使う列の数 3 にしました ' +
        '(出力の値の数は、データセットの決まり (異常の検知では学習に使う列の数) のままです)。',
    )
    expect(notes[0]).not.toContain('オートエンコーダー')
  })

  it('度合いの決め方に答えていない問題の設定では, 自己符号化器と言わずに未回答を知らせる', () => {
    const unanswered: DatasetInfo = {
      ...readings,
      anomaly: { ...readings.anomaly!, score: null },
    }
    const { spec, notes } = applyDatasetInputs(autoencoder, unanswered, units)
    expect(spec.nodes.dec2!.params).toMatchObject({ out_features: 3 })
    expect(notes[0]).toBe(
      '問題 機械の異常 は異常の検知なので、入力と出力の幅を、学習に使う列の数 3 にしました ' +
        '(異常スコアの決め方がまだ決まっていないので、出力の値の数は、データセットの決まり (異常の検知では学習に使う列の数) のままです。' +
        '正解ラベルの列 is_anomaly は数えません)。',
    )
  })

  it('距離に基づく度合いの問題の設定では, モデルの定義が要らないと知らせて何も変えない', () => {
    const distance: DatasetInfo = {
      ...readings,
      anomaly: { ...readings.anomaly!, score: 'distance' },
    }
    const { spec, notes } = applyDatasetInputs(autoencoder, distance, units)
    expect(spec).toBe(autoencoder)
    expect(notes).toEqual([
      '問題 機械の異常 の異常スコアの決め方が距離に基づく方法 (学習しない) なので、' +
        'モデルの定義は必要ありません。何も変えていません。',
    ])
    expect(datasetSummary(distance, TASKS)).toMatch(/^データセットを読みました: /)
  })
})

describe('applyDatasetInputs (効果を見積もる)', () => {
  /** 同梱の例 tabular_uplift の形 (16 列を重みを共有しない 2 つの枝に通す) */
  const twoHeads: Spec = {
    ...emptySpec(),
    inputs: { x: { shape: [8, 16] } },
    nodes: {
      treated1: { unit: 'nn.Linear', params: { in_features: 16, out_features: 32 }, inputs: 'x' },
      treated2: {
        unit: 'nn.Linear',
        params: { in_features: 32, out_features: 1 },
        inputs: 'treated1',
      },
      control1: { unit: 'nn.Linear', params: { in_features: 16, out_features: 32 }, inputs: 'x' },
      control2: {
        unit: 'nn.Linear',
        params: { in_features: 32, out_features: 1 },
        inputs: 'control1',
      },
    },
    outputs: { treated: 'treated2', control: 'control2' },
  }
  /** 処置の列を除いた学習に使う 5 列の介入の記録の表 */
  const log: DatasetInfo = {
    path: '/data/log',
    inputs: [{ name: 'x', shape: [4, 5], dtype: 'float32', dataset_shape: [null, 5] }],
    task: 'uplift',
    target: 'purchased',
    classes: null,
    outputs: 1,
    uplift: {
      columns: 5,
      outcome: 'purchased',
      treatment: 'coupon',
      id: 'customer_id',
      problem: 'クーポンの効果',
    },
  }

  it('入力の幅を学習に使う列の数にし, 2 つの出力を 1 にし, 隠れ層の幅は変えず, 決め方を初めに知らせる', () => {
    const { spec, notes } = applyDatasetInputs(twoHeads, log, units)
    expect(spec.inputs.x!.shape).toEqual([4, 5])
    expect(spec.nodes.treated1!.params).toEqual({ in_features: 5, out_features: 32 })
    expect(spec.nodes.control1!.params).toEqual({ in_features: 5, out_features: 32 })
    expect(spec.nodes.treated2!.params).toEqual({ in_features: 32, out_features: 1 })
    expect(spec.nodes.control2!.params).toEqual({ in_features: 32, out_features: 1 })
    expect(notes[0]).toBe(
      '問題 クーポンの効果 は効果の見積もりなので、入力の幅を、学習に使う列の数 5 にしました。' +
        '入力に入れない列: 処置 (行動したかどうか。クーポンを配ったかなど) の列 coupon、' +
        '結果 (行動の後にどうなったか。買ったかなど) の列 purchased、行を見分ける id の列 customer_id。' +
        '効果は処置したときとしないときの結果の差として学ぶので、処置と結果は入力に入れません。' +
        '効果の見積もりの 2 つの出力 (処置したときと、しないときの結果の予測) は、' +
        'どちらも 1 行に 1 つの値です。',
    )
    expect(notes).toContain('treated1 の in_features を 5 にしました。')
    expect(notes).toContain('treated2 の out_features を 1 にしました。')
    expect(notes).toContain('control2 の out_features を 1 にしました。')
    expect(datasetSummary(log, TASKS)).toBe(
      'データセットから入れました: 入力 x [4, 5]、タスク 効果を見積もる (uplift)、目的変数 purchased、出力の値の数 1。',
    )
  })

  it('テンプレート tabular_uplift のままなら, 書き換えたテンプレートに入れて今と同じ定義にし, 出力は 1 のままと知らせる', () => {
    const places: Places = {
      features: [
        inputAt('x', 1),
        paramAt('treated1', 'in_features'),
        paramAt('control1', 'in_features'),
      ],
    }
    const { spec, notes, values } = viaTemplate('tabular_uplift', twoHeads, places, log)
    expect(values).toEqual({ features: 5 })
    expect(spec).toEqual(applyDatasetInputs(twoHeads, log, units).spec)
    expect(notes).toContain(
      'テンプレートの引数 features (学習に使う列の数) を 16 から 5 にしました ' +
        '(入力 x の形の 2 番目、treated1 の in_features、control1 の in_features)。',
    )
    expect(notes.at(-1)).toBe(
      '出力 treated と control の値の数はテンプレートの 1 のままです。' +
        '効果の見積もりの 2 つの出力は、どちらも 1 行に 1 つの値を出します。',
    )
  })

  it('出す値の数が違う出力も 1 にし, 名前の分からない列は役だけを出す', () => {
    const wide: Spec = {
      ...twoHeads,
      nodes: {
        ...twoHeads.nodes,
        control2: { ...twoHeads.nodes.control2!, params: { in_features: 32, out_features: 3 } },
      },
    }
    const plain: DatasetInfo = {
      ...log,
      uplift: { columns: 5, outcome: 'purchased', treatment: null, id: null, problem: null },
    }
    const { spec, notes } = applyDatasetInputs(wide, plain, units)
    expect(spec.nodes.control2!.params).toEqual({ in_features: 32, out_features: 1 })
    expect(notes[0]).toBe(
      '効果の見積もりのデータセットなので、入力の幅を、学習に使う列の数 5 にしました。' +
        '入力に入れない列: 処置 (行動したかどうか。クーポンを配ったかなど) の列、' +
        '結果 (行動の後にどうなったか。買ったかなど) の列 purchased、行を見分ける id の列。' +
        '効果は処置したときとしないときの結果の差として学ぶので、処置と結果は入力に入れません。' +
        '効果の見積もりの 2 つの出力 (処置したときと、しないときの結果の予測) は、' +
        'どちらも 1 行に 1 つの値です。',
    )
  })

  it('out_features が無いつなぎ元の出力は手で入れるよう知らせる', () => {
    const relu: Spec = {
      ...twoHeads,
      nodes: { ...twoHeads.nodes, act: { unit: 'nn.ReLU', inputs: 'control2' } },
      outputs: { treated: 'treated2', control: 'act' },
    }
    const { notes } = applyDatasetInputs(relu, log, units)
    expect(notes).toContain('出力 control の大きさ 1 は最後の部品の引数に手で入れてください。')
  })
  /** 同梱の例 tabular_uplift_s の形 (特徴の 16 列と処置の 1 列を 1 つの予測に通す) */
  const oneHead: Spec = {
    ...emptySpec(),
    inputs: { x: { shape: [8, 17] } },
    nodes: {
      outcome1: { unit: 'nn.Linear', params: { in_features: 17, out_features: 32 }, inputs: 'x' },
      outcome_act: { unit: 'nn.ReLU', inputs: 'outcome1' },
      outcome2: {
        unit: 'nn.Linear',
        params: { in_features: 32, out_features: 1 },
        inputs: 'outcome_act',
      },
    },
    outputs: { outcome: 'outcome2' },
  }
  /** S-learner の問題の設定で読んだ記録 (骨組みが入力 x の終わりに処置の列を足す) */
  const sLog: DatasetInfo = { ...log, offsets: { x: 1 } }

  it('約束の入力の offset を入力の幅に足し, S-learner の決め方を初めに知らせる', () => {
    const { spec, notes } = applyDatasetInputs(oneHead, sLog, units)
    expect(spec.inputs.x!.shape).toEqual([4, 6])
    expect(spec.nodes.outcome1!.params).toEqual({ in_features: 6, out_features: 32 })
    expect(spec.nodes.outcome2!.params).toEqual({ in_features: 32, out_features: 1 })
    expect(notes[0]).toBe(
      '問題 クーポンの効果 は効果の見積もりで、処置を入力に含めて 1 つのモデルで学ぶ方式 (S-learner) なので、' +
        '入力の幅を 6 にしました。学習に使う列の数 5 に、処置の列 coupon の 1 列を足した数です ' +
        '(学習のスクリプトが、処置の値の 1 か 0 を入力の最後の列に足します)。' +
        '入力に入れない列: 結果 (行動の後にどうなったか。買ったかなど) の列 purchased、' +
        '行を見分ける id の列 customer_id。' +
        '出力 (結果の予測) は 1 行に 1 つの値です。効果は、処置を 1 にした予測から 0 にした予測を引いて求めます。',
    )
    expect(notes).toContain('outcome1 の in_features を 6 にしました。')
    // データセットの要約は書き出した表の幅のまま
    expect(datasetSummary(sLog, TASKS)).toBe(
      'データセットから入れました: 入力 x [4, 5]、タスク 効果を見積もる (uplift)、目的変数 purchased、出力の値の数 1。',
    )
  })

  it('テンプレート tabular_uplift_s のままなら, features を学習に使う列の数 + 1 にし, 出力は 1 のままと知らせる', () => {
    const places: Places = { features: [inputAt('x', 1), paramAt('outcome1', 'in_features')] }
    const { spec, notes, values } = viaTemplate('tabular_uplift_s', oneHead, places, sLog)
    expect(values).toEqual({ features: 6 })
    expect(spec).toEqual(applyDatasetInputs(oneHead, sLog, units).spec)
    expect(notes).toContain(
      'テンプレートの引数 features (学習に使う列の数) を 17 から 6 にしました ' +
        '(入力 x の形の 2 番目、outcome1 の in_features)。',
    )
    expect(notes.at(-1)).toBe(
      '出力 outcome の値の数はテンプレートの 1 のままです。結果の予測は 1 行に 1 つの値を出します。',
    )
  })
})

describe('applyDatasetInputs (価格の最適化)', () => {
  /** 同梱の例 tabular_price の形 (特徴の 16 列と値段の 1 列を通し, 最後に softplus) */
  const sales: Spec = {
    ...emptySpec(),
    inputs: { x: { shape: [8, 17] } },
    nodes: {
      units1: { unit: 'nn.Linear', params: { in_features: 17, out_features: 32 }, inputs: 'x' },
      units_act: { unit: 'nn.ReLU', inputs: 'units1' },
      units2: {
        unit: 'nn.Linear',
        params: { in_features: 32, out_features: 1 },
        inputs: 'units_act',
      },
      units_softplus: { unit: 'nn.Softplus', inputs: 'units2' },
    },
    outputs: { units: 'units_softplus' },
  }
  /** 特徴の 4 列と値段の 1 列の値段を変えた記録の表 */
  const record: DatasetInfo = {
    path: '/data/sales',
    inputs: [{ name: 'x', shape: [4, 5], dtype: 'float32', dataset_shape: [null, 5] }],
    task: 'price',
    target: 'units',
    classes: null,
    outputs: 1,
    price: {
      columns: 5,
      price: 'price',
      units: 'units',
      cost: 'unit_cost',
      product: 'product_id',
      id: 'record_id',
      problem: '値段の見直し',
    },
  }

  /** 出力の値の数を変えないことの通知 */
  const kept =
    '出力の値の数は変えていません (販売数の予測は 1 行に 1 つの値なので、テンプレートの 1 のまま使います)。'

  it('入力の幅を特徴の列と値段の列の数にし, 出力の値の数は変えず, 決め方を初めに知らせる', () => {
    const { spec, notes } = applyDatasetInputs(sales, record, units)
    expect(spec.inputs.x!.shape).toEqual([4, 5])
    expect(spec.nodes.units1!.params).toEqual({ in_features: 5, out_features: 32 })
    expect(spec.nodes.units2!.params).toEqual({ in_features: 32, out_features: 1 })
    expect(notes[0]).toBe(
      '問題 値段の見直し は価格の最適化なので、' +
        '入力の幅を、商品の特徴の列と値段の列を合わせた 5 列にしました。' +
        '値段 (商品の売り値) の列 price は入力の最後の列です。' +
        '次の列は入力に入れません: 販売数 (予測する値) の列 units、' +
        '原価 (仕入れか作るのにかかる値段。利益の計算に使う) の列 unit_cost、' +
        '商品の id (値段を選ぶ単位) の列 product_id、行を見分ける id の列 record_id。',
    )
    expect(notes).toContain('units1 の in_features を 5 にしました。')
    expect(notes.at(-1)).toBe(kept)
    expect(datasetSummary(record, TASKS)).toBe(
      'データセットから入れました: 入力 x [4, 5]、タスク 価格の最適化、目的変数 units、出力の値の数 1。',
    )
  })

  it('テンプレート tabular_price のままなら, 書き換えたテンプレートに入れて今と同じ定義にし, 出力は変えないと知らせる', () => {
    const places: Places = { features: [inputAt('x', 1), paramAt('units1', 'in_features')] }
    const { spec, notes, values } = viaTemplate('tabular_price', sales, places, record)
    expect(values).toEqual({ features: 5 })
    expect(spec).toEqual(applyDatasetInputs(sales, record, units).spec)
    expect(notes).toContain(
      'テンプレートの引数 features (学習に使う列の数) を 17 から 5 にしました (入力 x の形の 2 番目、units1 の in_features)。',
    )
    expect(notes.at(-1)).toBe(kept)
  })

  it('出力の前の全結合の値の数は書き換えず, 無い原価と商品の id の列と分からない幅は出さない', () => {
    const wide: Spec = {
      ...sales,
      nodes: {
        ...sales.nodes,
        units2: { ...sales.nodes.units2!, params: { in_features: 32, out_features: 3 } },
      },
    }
    const bare: DatasetInfo = {
      ...record,
      price: { columns: null, price: null, units: 'units', cost: null, product: null, id: null },
    }
    const { spec, notes } = applyDatasetInputs(wide, bare, units)
    expect(spec.nodes.units2!.params).toEqual({ in_features: 32, out_features: 3 })
    expect(notes[0]).toBe(
      '価格の最適化のデータセットなので、' +
        '入力の幅はデータセットの入力の幅のままにしました (商品の特徴の列と値段の列を合わせた数)。' +
        '値段 (商品の売り値) の列は入力の最後の列です。' +
        '次の列は入力に入れません: 販売数 (予測する値) の列 units、行を見分ける id の列。',
    )
    expect(notes.at(-1)).toBe(kept)
  })

  it('価格の最適化でないデータセットでは, softplus の前を書き換えない', () => {
    const regression: DatasetInfo = { ...record, task: 'regression', price: null }
    const { spec, notes } = applyDatasetInputs(sales, regression, units)
    expect(spec.nodes.units2!.params).toEqual({ in_features: 32, out_features: 1 })
    expect(notes).toContain('出力の大きさ 1 は最後の部品の引数に手で入れてください。')
  })
})

describe('applyDatasetInputs (需要の予測と発注)', () => {
  /** 同梱の例 tabular_demand の形 (16 列を通し, 9 つの水準の値に softplus をかけて前から足す) */
  const quantiles: Spec = {
    ...emptySpec(),
    inputs: { x: { shape: [8, 16] } },
    nodes: {
      demand1: { unit: 'nn.Linear', params: { in_features: 16, out_features: 32 }, inputs: 'x' },
      demand_act: { unit: 'nn.ReLU', inputs: 'demand1' },
      demand2: {
        unit: 'nn.Linear',
        params: { in_features: 32, out_features: 9 },
        inputs: 'demand_act',
      },
      demand_softplus: { unit: 'nn.Softplus', inputs: 'demand2' },
      demand_cumsum: { unit: 'op.CumSum', params: { dim: 1 }, inputs: 'demand_softplus' },
    },
    outputs: { quantiles: 'demand_cumsum' },
  }
  /** 学習に使う 5 列の需要の記録の表と, 問題の設定の 4 つの水準 */
  const record: DatasetInfo = {
    path: '/data/demand',
    inputs: [{ name: 'x', shape: [4, 5], dtype: 'float32', dataset_shape: [null, 5] }],
    task: 'demand',
    target: 'demand',
    classes: null,
    outputs: 4,
    demand: {
      columns: 5,
      units: 'units',
      product: 'product_id',
      date: 'date',
      stock: 'stock',
      id: 'record_id',
      levels: [0.1, 0.5, 0.75, 0.9],
      levels_from: 'problem',
      notes: [],
      problem: '発注の見直し',
    },
  }

  it('入力の幅を学習に使う列の数にし, 出力の値の数を水準の数にして, 決め方を知らせる', () => {
    const { spec, notes } = applyDatasetInputs(quantiles, record, units)
    expect(spec.inputs.x!.shape).toEqual([4, 5])
    expect(spec.nodes.demand1!.params).toEqual({ in_features: 5, out_features: 32 })
    expect(spec.nodes.demand2!.params).toEqual({ in_features: 32, out_features: 4 })
    expect(spec.nodes.demand_cumsum!.params).toEqual({ dim: 1 })
    expect(notes[0]).toBe(
      '問題 発注の見直し は需要の予測と発注なので、' +
        '入力の幅を、学習に使う 5 列にしました ' +
        '(商品の特徴、過去の販売数のラグと移動平均、曜日などの列)。' +
        '次の列は入力に入れません: ' +
        '日ごとの販売数 (予測期間の合計が予測する値) の列 units、' +
        '商品の id (発注の数を決める単位) の列 product_id、日付 (発注を決める日) の列 date、' +
        '在庫の数 (発注の数から引く) の列 stock、行を見分ける id の列 record_id。',
    )
    expect(notes).toContain('demand1 の in_features を 5 にしました。')
    expect(notes.at(-1)).toBe(
      '出力 quantiles の値の数を、学ぶ分位点の水準 (0.1, 0.5, 0.75, 0.9) の数 4 ' +
        '(問題 発注の見直し の水準。水準ごとに 1 つの値) にしました ' +
        '(demand2 の out_features を 9 から 4 に)。',
    )
    expect(datasetSummary(record, TASKS)).toBe(
      'データセットから入れました: 入力 x [4, 5]、タスク 需要の予測と発注、目的変数 demand、出力の値の数 4。',
    )
  })

  it('テンプレート tabular_demand のままなら, 水準の数を渡して今と同じ定義にし, 水準の決め方を知らせる', () => {
    const places: Places = {
      features: [inputAt('x', 1), paramAt('demand1', 'in_features')],
      levels: [paramAt('demand2', 'out_features')],
    }
    const { spec, notes, values } = viaTemplate('tabular_demand', quantiles, places, record)
    expect(values).toEqual({ features: 5, levels: 4 })
    expect(spec).toEqual(applyDatasetInputs(quantiles, record, units).spec)
    expect(notes.at(-1)).toBe(
      '出力 quantiles の値の数を、学ぶ分位点の水準 (0.1, 0.5, 0.75, 0.9) の数 4 ' +
        '(問題 発注の見直し の水準。水準ごとに 1 つの値) にしました ' +
        '(テンプレートの引数 levels を 9 から 4 に: demand2 の out_features)。',
    )
    // 水準が分からなければ水準の数は渡さず, 今の値のまま
    const unknown = { ...record, outputs: null, demand: { ...record.demand!, levels: null } }
    const without = viaTemplate('tabular_demand', quantiles, places, unknown)
    expect(without.values).toEqual({ features: 5 })
    expect(without.spec).toEqual(applyDatasetInputs(quantiles, unknown, units).spec)
    expect(without.notes.at(-1)).toContain('学ぶ分位点の水準の数は問題が決めるので')
  })

  it('学習の設定の水準と食い違いの通知を入れ, 同じ数なら値の数を変えずに知らせる', () => {
    const configured: DatasetInfo = {
      ...record,
      outputs: 3,
      demand: {
        ...record.demand!,
        levels: [0.25, 0.5, 0.75],
        levels_from: 'config',
        notes: ['学習の設定の水準の数 3 は問題の水準の数 4 と違います'],
      },
    }
    const three: Spec = {
      ...quantiles,
      nodes: {
        ...quantiles.nodes,
        demand2: { ...quantiles.nodes.demand2!, params: { in_features: 32, out_features: 3 } },
      },
    }
    const { spec, notes } = applyDatasetInputs(three, configured, units)
    expect(spec.nodes.demand2!.params).toEqual({ in_features: 32, out_features: 3 })
    expect(notes[1]).toBe('学習の設定の水準の数 3 は問題の水準の数 4 と違います')
    expect(notes.at(-1)).toBe(
      '出力 quantiles の値の数は、学ぶ分位点の水準 (0.25, 0.5, 0.75) の数 3 ' +
        '(学習のプロジェクトの設定にある水準。水準ごとに 1 つの値) のままです (demand2 の out_features)。',
    )
  })

  it('水準が分からなければ出力の値の数を変えず, 無い在庫の数の列と分からない名前は出さない', () => {
    const bare: DatasetInfo = {
      ...record,
      outputs: null,
      demand: { columns: null, units: 'units', stock: null, levels: null, notes: [] },
    }
    const { spec, notes } = applyDatasetInputs(quantiles, bare, units)
    expect(spec.nodes.demand2!.params).toEqual({ in_features: 32, out_features: 9 })
    expect(notes[0]).toBe(
      '需要の記録のデータセットなので、入力の幅はデータセットの入力の幅のままにしました ' +
        '(商品の特徴、過去の販売数のラグと移動平均、曜日などの列)。' +
        '次の列は入力に入れません: ' +
        '日ごとの販売数 (予測期間の合計が予測する値) の列 units、' +
        '商品の id (発注の数を決める単位) の列、日付 (発注を決める日) の列、行を見分ける id の列。',
    )
    expect(notes.at(-1)).toBe(
      '学ぶ分位点の水準の数は問題が決めるので、出力の値の数は変えていません。' +
        '需要の予測と発注の問題を選び、保存先を確認してから入れ直すと、水準の数にします。',
    )
  })

  it('形を変える部品の後ろの出力は, 手で入れるよう知らせる', () => {
    const reshaped: Spec = {
      ...quantiles,
      nodes: {
        ...quantiles.nodes,
        demand_cumsum: { unit: 'op.Reshape', params: { shape: [9] }, inputs: 'demand_softplus' },
      },
    }
    const { spec, notes } = applyDatasetInputs(reshaped, record, units)
    expect(spec.nodes.demand2!.params).toEqual({ in_features: 32, out_features: 9 })
    expect(notes.at(-1)).toBe(
      '出力の値の数 4 (学ぶ分位点の水準 (0.1, 0.5, 0.75, 0.9) の数。問題 発注の見直し の水準) は、' +
        '最後の部品の引数に手で入れてください。',
    )
  })
})

describe('applyDatasetInputs (テンプレートのままのファイルの組)', () => {
  /** 同梱の例 unet_segmentation の入力と最初と最後の畳み込み (3 チャンネル, 2 クラス) */
  const unet: Spec = {
    ...emptySpec(),
    inputs: { image: { shape: [4, 3, 32, 32] } },
    nodes: {
      enc1a: {
        unit: 'nn.Conv2d',
        params: { in_channels: 3, out_channels: 16, kernel_size: 3 },
        inputs: 'image',
      },
      head: {
        unit: 'nn.Conv2d',
        params: { in_channels: 16, out_channels: 2, kernel_size: 1 },
        inputs: 'enc1a',
      },
    },
    outputs: { logits: 'head' },
  }
  /** 同梱の例 point_cloud_predictor の入力と復号と並べ直し (入力 512 点, 出す点 256) */
  const predictor: Spec = {
    ...emptySpec(),
    inputs: { observed: { shape: [4, 512, 3] } },
    nodes: {
      encode1: {
        unit: 'nn.Linear',
        params: { in_features: 3, out_features: 64 },
        inputs: 'observed',
      },
      decode2: {
        unit: 'nn.Linear',
        params: { in_features: 64, out_features: 768 },
        inputs: 'encode1',
      },
      cloud: { unit: 'op.Reshape', params: { shape: [256, 3] }, inputs: 'decode2' },
    },
    outputs: { cloud: 'cloud' },
  }

  it('テンプレート unet_segmentation のままなら, チャンネル数とクラス数を渡して今と同じ定義にする', () => {
    const places: Places = {
      channels: [inputAt('image', 1), paramAt('enc1a', 'in_channels')],
      classes: [paramAt('head', 'out_channels')],
    }
    const { spec, notes, values } = viaTemplate('unet_segmentation', unet, places, masks)
    expect(values).toEqual({ channels: 1, classes: 3 })
    expect(spec).toEqual(applyDatasetInputs(unet, masks, units).spec)
    expect(spec.inputs.image!.shape).toEqual([4, 1, 32, 32])
    expect(notes.at(-1)).toBe(
      'テンプレートの引数 classes (クラス数) を 2 から 3 にしました (head の out_channels)。',
    )
    // タスクの無い (出す値の数の分からない) データセットはクラス数を渡さない
    const unknown = { ...masks, outputs: null }
    const without = viaTemplate('unet_segmentation', unet, places, unknown)
    expect(without.values).toEqual({ channels: 1 })
    expect(without.notes.at(-1)).toBe(
      'タスクを決めていないデータセットなので、出力の大きさは変えていません。',
    )
  })

  /** 点群のテンプレートの引数の場所 */
  const cloudPlaces: Places = {
    points_in: [inputAt('observed', 1)],
    points_out: [
      paramAt('decode2', 'out_features', 3),
      { kind: 'shape', owner: 'cloud', key: 0, scale: 1 },
    ],
  }

  it('テンプレート point_cloud_predictor のままなら, 入力の点の数と出す点の数を渡して今と同じ定義にする', () => {
    const observed: DatasetInfo = {
      ...clouds,
      inputs: [{ ...clouds.inputs[0]!, name: 'observed', shape: [4, 128, 3] }],
    }
    const { spec, notes, values } = viaTemplate(
      'point_cloud_predictor',
      predictor,
      cloudPlaces,
      observed,
    )
    expect(values).toEqual({ points_in: 128, points_out: 1024 })
    expect(spec).toEqual(applyDatasetInputs(predictor, observed, units).spec)
    expect(spec.inputs.observed!.shape).toEqual([4, 128, 3])
    expect(spec.nodes.decode2!.params).toEqual({ in_features: 64, out_features: 3072 })
    expect(spec.nodes.cloud!.params).toEqual({ shape: [1024, 3] })
    expect(notes).toContain(
      'テンプレートの引数 points_in (入力の点の数) を 512 から 128 にしました (入力 observed の形の 2 番目)。',
    )
    expect(notes.at(-1)).toBe(
      'テンプレートの引数 points_out (出す点の数) を 256 から 1024 にしました ' +
        '(decode2 の out_features (× 3)、cloud の shape の 1 番目)。',
    )
  })

  it('テンプレート point_cloud_classifier のままなら, 点の数とクラス数を渡す', () => {
    /** 同梱の例 point_cloud_classifier の入力と最初と最後の全結合 (1024 点, 10 クラス) */
    const classifier: Spec = {
      ...emptySpec(),
      inputs: { points: { shape: [4, 1024, 3] } },
      nodes: {
        encode1: {
          unit: 'nn.Linear',
          params: { in_features: 3, out_features: 64 },
          inputs: 'points',
        },
        head2: {
          unit: 'nn.Linear',
          params: { in_features: 64, out_features: 10 },
          inputs: 'encode1',
        },
      },
      outputs: { logits: 'head2' },
    }
    const places: Places = {
      points: [inputAt('points', 1)],
      classes: [paramAt('head2', 'out_features')],
    }
    const furniture: DatasetInfo = {
      path: '/data/furniture',
      inputs: [{ name: 'points', shape: [4, 256, 3], dtype: 'float32' }],
      task: 'classification',
      target: 'label',
      classes: ['chair', 'monitor', 'toilet'],
      outputs: 3,
    }
    const { spec, notes, values } = viaTemplate(
      'point_cloud_classifier',
      classifier,
      places,
      furniture,
    )
    expect(values).toEqual({ points: 256, classes: 3 })
    expect(spec.inputs.points!.shape).toEqual([4, 256, 3])
    expect(spec.nodes.head2!.params).toEqual({ in_features: 64, out_features: 3 })
    expect(notes.at(-1)).toBe(
      'テンプレートの引数 classes (クラス数) を 10 から 3 にしました (head2 の out_features)。',
    )
  })

  it('テンプレートの入力と名前の違うデータセットの入力は, テンプレートの入力の名前を変えずに入れない', () => {
    const { spec, notes, values } = viaTemplate(
      'point_cloud_predictor',
      predictor,
      cloudPlaces,
      clouds,
    )
    expect(values).toEqual({ points_in: 512, points_out: 1024 })
    expect(Object.keys(spec.inputs)).toEqual(['observed'])
    expect(spec.nodes.encode1!.inputs).toBe('observed')
    expect(spec.nodes.cloud!.params).toEqual({ shape: [1024, 3] })
    expect(notes).toContain(
      'データセットの入力 capture はテンプレート point_cloud_predictor の入力 (observed) と名前が違うので、' +
        '定義に入れていません (テンプレートの入力の名前は学習のスクリプトとの約束なので変えません)。',
    )
    expect(notes.join('\n')).not.toContain('の名前を capture にしました')
  })

  it('次元の数がテンプレートの入力と違うデータセットの入力からは, 引数を決めずに知らせる', () => {
    const flat: DatasetInfo = {
      ...clouds,
      inputs: [{ name: 'observed', shape: [4, 7], dtype: 'float32' }],
    }
    const { values, notes } = templateValues(
      {
        name: 'point_cloud_predictor',
        args: [{ name: 'points_in', value: 512, places: [inputAt('observed', 1)] }],
      },
      predictor,
      flat,
    )
    expect(values).toEqual({})
    expect(notes).toEqual([
      'データセットの入力 observed [4, 7] はテンプレートの入力 observed と次元の数が違うので、' +
        'テンプレートの引数 points_in (入力の点の数) は今の 512 のままです。',
    ])
  })

  it('GAN の生成器は雑音の幅を決めず, 出す 1 行の幅をデータセットの幅にし, 出す値の数を使わないと知らせる', () => {
    const generator: Spec = {
      ...emptySpec(),
      inputs: { z: { shape: [8, 16] } },
      nodes: {
        fc1: { unit: 'nn.Linear', params: { in_features: 16, out_features: 32 }, inputs: 'z' },
        fc2: { unit: 'nn.Linear', params: { in_features: 32, out_features: 10 }, inputs: 'fc1' },
      },
      outputs: { fake: 'fc2' },
    }
    const places: Places = {
      noise: [inputAt('z', 1), paramAt('fc1', 'in_features')],
      features: [paramAt('fc2', 'out_features')],
    }
    const { spec, notes, values } = viaTemplate('gan_generator', generator, places, table)
    expect(values).toEqual({ features: 7 })
    expect(Object.keys(spec.inputs)).toEqual(['z'])
    expect(spec.inputs.z!.shape).toEqual([8, 16])
    expect(spec.nodes.fc1!.params).toEqual({ in_features: 16, out_features: 32 })
    expect(spec.nodes.fc2!.params).toEqual({ in_features: 32, out_features: 7 })
    expect(notes).toContain(
      'テンプレートの引数 noise (ノイズの幅) はデータの幅でないので、データセットから決めずに今の 16 のままです。',
    )
    expect(notes.at(-1)).toBe(
      'データセットが決める出力の値の数 3 は使っていません。テンプレート gan_generator の出力の大きさは、テンプレートの決まりに従います。' +
        '出力 fake は生成する行なので 1 行の幅。',
    )
  })

  it('データセットで決まらない軸の引数は渡さない', () => {
    const match: TemplateMatch = {
      name: 'point_cloud_predictor',
      args: [{ name: 'points_in', value: 512, places: [inputAt('observed', 1)] }],
    }
    const varied: DatasetInfo = {
      ...clouds,
      inputs: [{ ...clouds.inputs[0]!, dataset_shape: [null, null, 3] }],
    }
    expect(templateValues(match, predictor, varied)).toEqual({ values: {}, notes: [] })
  })
})

describe('sameDefinition', () => {
  it('名前だけが違う定義は同じとみなし, 中身が違えば違う', () => {
    const spec: Spec = { ...emptySpec(), inputs: { x: { shape: [4, 3] } } }
    expect(sameDefinition({ ...spec, name: 'a' }, { ...spec, name: 'b' })).toBe(true)
    expect(sameDefinition(spec, { ...spec, inputs: { x: { shape: [4, 5] } } })).toBe(false)
  })
})

it('結果の通知のタスクと正解の種類はバックエンドの名前にする. 表に無い値は英字のまま出す', () => {
  const info = {
    inputs: [{ name: 'x', shape: [4, 3] }],
    task: 'forecasting',
    target: 'y',
    target_kind: 'point_cloud',
  } as unknown as DatasetInfo
  expect(datasetSummary(info, TASKS, ENTRIES)).toContain('タスク 時系列の予測、正解 y (点群)')
  // 名前を読む前 (空の表) は英字のまま
  expect(datasetSummary(info)).toContain('タスク forecasting、正解 y (point_cloud)')
  const other = { ...info, task: 'toString', target_kind: 'toString' } as unknown as DatasetInfo
  expect(datasetSummary(other, TASKS, ENTRIES)).toContain('タスク toString、正解 y (toString)')
})

describe('applyDatasetInputs (学習済みの重みの画像の分類のテンプレート)', () => {
  /** ML-ModelControl の同梱の例 pretrained_image_classifier と同じ形の定義 */
  function pretrained(): Spec {
    return {
      ...emptySpec(),
      inputs: { image: { shape: [4, 3, 224, 224] } },
      nodes: {
        backbone: {
          unit: 'tv.Model',
          params: { name: 'resnet18', weights: 'IMAGENET1K_V1' },
          inputs: 'image',
        },
        head: {
          unit: 'nn.Linear',
          params: { in_features: 1000, out_features: 10 },
          inputs: 'backbone',
        },
      },
      outputs: { logits: 'head' },
    }
  }

  /** 画像の分類のデータセット (チャンネル数を選ぶ) */
  function images(channels: number): DatasetInfo {
    return {
      path: '/data/shapes',
      inputs: [{ name: 'image', shape: [4, channels, 28, 28], dtype: 'float32' }],
      task: 'classification',
      target: 'label',
      classes: ['circle', 'square'],
      outputs: 2,
    }
  }

  it('3 チャンネルの画像なら, 入力の形と頭のクラス数だけを合わせる', () => {
    const { spec, notes } = applyDatasetInputs(pretrained(), images(3), units)
    expect(spec.inputs.image!.shape).toEqual([4, 3, 28, 28])
    expect(spec.nodes.backbone!.params).toEqual({ name: 'resnet18', weights: 'IMAGENET1K_V1' })
    expect(spec.nodes.head!.params).toEqual({ in_features: 1000, out_features: 2 })
    expect(notes.join('\n')).not.toContain('tv.Model')
  })

  it('3 チャンネルでない画像なら, RGB への変換を足す案内を出す', () => {
    const { notes } = applyDatasetInputs(pretrained(), images(1), units)
    expect(notes).toContain(tvChannelsNote('backbone', 'image', 1))
    expect(tvChannelsNote('backbone', 'image', 1)).toContain('「RGB への変換」')
  })
})

describe('applyDatasetInputs (雑音の除去のテンプレート)', () => {
  /** 同梱の例 denoise_audio を縮めた定義 (波形 x から差分を推定して入力に足す. 1 チャンネル) */
  function denoiseSpec(): Spec {
    return {
      ...emptySpec(),
      inputs: { x: { shape: [2, 1, 16000] } },
      nodes: {
        enc: {
          unit: 'nn.Conv1d',
          params: { in_channels: 1, out_channels: 32, kernel_size: 7, padding: 3 },
          inputs: 'x',
        },
        enc_act: { unit: 'nn.PReLU', inputs: 'enc' },
        head: {
          unit: 'nn.Conv1d',
          params: { in_channels: 32, out_channels: 1, kernel_size: 1 },
          inputs: 'enc_act',
        },
        add: { unit: 'op.Add', inputs: { xs: ['x', 'head'] } },
      },
      outputs: { denoised: 'add' },
    }
  }

  /** 雑音の入った波形と, 入力にそろえた正解の音声のデータセット (ML-EDA の model_inputs. 2 チャンネルを 4 秒) */
  const STEREO: DatasetInfo = {
    path: '/data/noisy',
    inputs: [
      { name: 'x', shape: [4, 2, 64000], dtype: 'float32', dataset_shape: [null, 2, 64000] },
    ],
    task: null,
    target: 'clean',
    target_kind: 'audio',
    outputs: 2,
  }

  /** テンプレート denoise_audio の書き換える場所 (ML-ModelControl の TEMPLATE_ARGS) */
  const places: Places = {
    channels: [inputAt('x', 1), paramAt('enc', 'in_channels'), paramAt('head', 'out_channels')],
  }

  it('テンプレートのままなら, チャンネル数と長さをデータセットの入力に合わせ, 保存を止める食い違いが残らない', () => {
    const { spec, notes, values } = viaTemplate('denoise_audio', denoiseSpec(), places, STEREO)
    expect(values).toEqual({ channels: 2 })
    // テンプレートの入力の名前はデータセットと同じ x なので, 形をデータセットの形で入れ直す
    expect(spec.inputs.x!.shape).toEqual([4, 2, 64000])
    expect(spec.nodes.enc!.params).toMatchObject({ in_channels: 2, out_channels: 32 })
    expect(spec.nodes.head!.params).toMatchObject({ in_channels: 32, out_channels: 2 })
    expect(notes.at(-1)).toBe(
      'テンプレートの引数 channels (チャンネル数) を 1 から 2 にしました ' +
        '(入力 x の形の 2 番目、enc の in_channels、head の out_channels)。',
    )
    expect(notes.join('\n')).not.toContain('名前が違う')
    // 「この場所に保存」を止める, データセットとの形の食い違いが無い
    expect(datasetMismatch(spec, STEREO)).toBeNull()
    // テンプレートを開いたまま (入力と出力を作る前) は, 長さが違うので保存を止める
    expect(datasetMismatch(denoiseSpec(), STEREO)).toContain(
      'データセットの入力の形 x [バッチ, 2, 64000] と今の定義の入力 x [2, 1, 16000] が違います',
    )
  })
})

describe('applyDatasetInputs (時間の区間のテンプレート)', () => {
  /** 刻みと隠れ層の軸を入れ替える部品と, 特徴ごとのバッチ正規化 */
  const withFrames = new Map([
    ...units,
    ['op.Transpose', unit('op.Transpose', ['dim0', 'dim1'])],
    ['nn.BatchNorm1d', unit('nn.BatchNorm1d', ['num_features'])],
  ])

  const WAV2VEC = { model: 'facebook/wav2vec2-base', revision: 'e'.repeat(40) }

  /** 同梱の例 pretrained_audio_segments と同じ形の定義 (学習済みの wav2vec 2.0 の後ろに刻みごとの頭) */
  function segmentsSpec(): Spec {
    return {
      ...emptySpec(),
      inputs: { input_values: { shape: [2, 160000] } },
      nodes: {
        backbone: {
          unit: 'hf.AutoAudioModel',
          params: { model_name: 'facebook/wav2vec2-base' },
          inputs: { input_values: 'input_values' },
        },
        to_features: {
          unit: 'op.Transpose',
          params: { dim0: 1, dim1: 2 },
          inputs: 'backbone:last_hidden_state',
        },
        norm: { unit: 'nn.BatchNorm1d', params: { num_features: 768 }, inputs: 'to_features' },
        to_steps: { unit: 'op.Transpose', params: { dim0: 1, dim1: 2 }, inputs: 'norm' },
        head: {
          unit: 'nn.Linear',
          params: { in_features: 768, out_features: 2 },
          inputs: 'to_steps',
        },
      },
      outputs: { logits: 'head' },
    }
  }

  /** 波形と区間の正解のデータセット (ML-EDA の model_inputs. 区間のラベルは 3 種類) */
  const SEGMENTS: DatasetInfo = {
    path: '/data/meetings',
    inputs: [
      { name: 'input_values', shape: [4, 80000], dtype: 'float32', feature_extractor: WAV2VEC },
    ],
    task: null,
    target: 'segments',
    classes: ['music', 'noise', 'speech'],
    target_kind: 'segments',
    outputs: 3,
  }

  it('頭の out_features をクラスの数に, 本体の model_name と revision を特徴の抽出にそろえる', () => {
    const { spec, notes } = applyDatasetInputs(segmentsSpec(), SEGMENTS, withFrames)
    expect(spec.inputs.input_values!.shape).toEqual([4, 80000])
    expect(spec.nodes.backbone!.params).toEqual({
      model_name: WAV2VEC.model,
      revision: WAV2VEC.revision,
    })
    expect(spec.nodes.head!.params).toEqual({ in_features: 768, out_features: 3 })
    // 正規化の幅は本体の隠れ層の大きさで, データセットでは変えない
    expect(spec.nodes.norm!.params).toEqual({ num_features: 768 })
    expect(notes).toContain('head の out_features を 3 にしました。')
    expect(notes).toContain(
      `backbone の revision を、データセットの前処理と同じ ${WAV2VEC.revision} にしました。`,
    )
    expect(notes.join('\n')).not.toContain('手で入れて')
  })
})

describe('applyDatasetInputs (文を出す学習済みのモデル)', () => {
  /** 学習済みの文から文へのモデル (hf.AutoModelForSeq2SeqLM. revision の既定は main) */
  const seq2seq: UnitSpec = {
    ...units.get('hf.AutoAudioModel')!,
    name: 'hf.AutoModelForSeq2SeqLM',
    inputs: [
      { name: 'input_ids', description: '', optional: false, variadic: false },
      { name: 'attention_mask', description: '', optional: true, variadic: false },
      { name: 'decoder_input_ids', description: '', optional: false, variadic: false },
    ],
    outputs: [{ name: 'logits', description: '', optional: false, variadic: false }],
  }
  /** 学習済みの画像から文へのモデル (hf.AutoModelForImageTextToText. revision の既定は main) */
  const captioner: UnitSpec = {
    ...seq2seq,
    name: 'hf.AutoModelForImageTextToText',
    inputs: [
      { name: 'pixel_values', description: '', optional: false, variadic: false },
      { name: 'decoder_input_ids', description: '', optional: false, variadic: false },
    ],
  }
  /** 学習済みの CTC で音声から文を出すモデル (hf.AutoModelForCTC. 文の側の入力は無い) */
  const ctc: UnitSpec = {
    ...seq2seq,
    name: 'hf.AutoModelForCTC',
    inputs: [
      { name: 'input_values', description: '', optional: true, variadic: false },
      { name: 'input_features', description: '', optional: true, variadic: false },
    ],
  }
  const withText = new Map([
    ...units,
    [seq2seq.name, seq2seq],
    [captioner.name, captioner],
    [ctc.name, ctc],
  ])

  const OPUS = { model: 'Helsinki-NLP/opus-mt-ja-en', revision: 'a'.repeat(40) }
  const VIT_GPT2 = { model: 'nlpconnect/vit-gpt2-image-captioning', revision: 'b'.repeat(40) }

  /** 同梱の例 pretrained_text_to_text と同じ形の定義 (学習済みの Marian をそのまま置く) */
  function translationSpec(): Spec {
    return {
      ...emptySpec(),
      inputs: {
        input_ids: { shape: [2, 16], dtype: 'int64' },
        attention_mask: { shape: [2, 16], dtype: 'int64', fill: 'ones' },
        decoder_input_ids: { shape: [2, 16], dtype: 'int64' },
      },
      nodes: {
        marian: {
          unit: seq2seq.name,
          params: { model_name: 'Helsinki-NLP/opus-mt-en-de' },
          inputs: {
            input_ids: 'input_ids',
            attention_mask: 'attention_mask',
            decoder_input_ids: 'decoder_input_ids',
          },
        },
      },
      outputs: { logits: 'marian:logits' },
    }
  }

  /** 同梱の例 pretrained_image_to_text と同じ形の定義 (学習済みの ViT と GPT-2 の組をそのまま置く) */
  function captionSpec(): Spec {
    return {
      ...emptySpec(),
      inputs: {
        pixel_values: { shape: [2, 3, 224, 224] },
        decoder_input_ids: { shape: [2, 16], dtype: 'int64' },
      },
      nodes: {
        vit_gpt2: {
          unit: captioner.name,
          params: { model_name: 'google/vit-base-patch16-224' },
          inputs: { pixel_values: 'pixel_values', decoder_input_ids: 'decoder_input_ids' },
        },
      },
      outputs: { logits: 'vit_gpt2:logits' },
    }
  }

  /** 翻訳の元の文と正解の文の組のデータセット (どちらも同じ tokenizer の番号) */
  const TRANSLATION: DatasetInfo = {
    path: '/data/sentences',
    inputs: [
      { name: 'input_ids', shape: [4, 64], dtype: 'int64', tokenizer: OPUS },
      { name: 'attention_mask', shape: [4, 64], dtype: 'int64' },
    ],
    task: null,
    target: 'en',
    target_kind: 'text',
    target_tokenizer: OPUS,
    outputs: 60716,
  }

  /** 画像と説明文の組のデータセット (画像は学習済みのモデルの画像の前処理器で変換したもの) */
  const CAPTION: DatasetInfo = {
    path: '/data/captions',
    inputs: [
      {
        name: 'pixel_values',
        shape: [4, 3, 224, 224],
        dtype: 'float32',
        image_processor: VIT_GPT2,
      },
    ],
    task: null,
    target: 'caption',
    target_kind: 'text',
    target_tokenizer: VIT_GPT2,
    outputs: 50257,
  }

  it('翻訳では, 入力の tokenizer と正解の tokenizer が集まるノードを 1 度だけそろえ, 教師の並びを残す', () => {
    const { spec, notes } = applyDatasetInputs(translationSpec(), TRANSLATION, withText)
    expect(spec.nodes.marian!.params).toEqual({ model_name: OPUS.model, revision: OPUS.revision })
    expect(spec.inputs.input_ids!.shape).toEqual([4, 64])
    expect(spec.inputs.attention_mask!.shape).toEqual([4, 64])
    expect(spec.inputs.decoder_input_ids).toEqual({ shape: [4, 16], dtype: 'int64' })
    expect(notes).toContain(
      `marian の model_name を、データセットの前処理と同じ ${OPUS.model} にしました。`,
    )
    // 正解の tokenizer は入力の前処理と同じなので, 同じことを 2 度知らせない
    expect(notes.join('\n')).not.toContain('正解の文の tokenizer')
    expect(notes).toContain(
      '出力 logits の語彙の数は、学習済みのモデルを読む marian が決めます。正解の文の語彙の数 60716 と同じかは、問題を選んで保存するときに確かめます。',
    )
    expect(datasetSummary(TRANSLATION, {}, { text: '文' })).toBe(
      'データセットから入れました: 入力 input_ids [4, 64]、attention_mask [4, 64]、正解 en (文)、語彙の数 60716。',
    )
  })

  it('画像の説明文では, 画像の前処理器と正解の tokenizer が集まるノードを 1 度だけそろえる', () => {
    const { spec, notes } = applyDatasetInputs(captionSpec(), CAPTION, withText)
    expect(spec.nodes.vit_gpt2!.params).toEqual({
      model_name: VIT_GPT2.model,
      revision: VIT_GPT2.revision,
    })
    expect(spec.inputs.pixel_values!.shape).toEqual([4, 3, 224, 224])
    expect(spec.inputs.decoder_input_ids).toEqual({ shape: [4, 16], dtype: 'int64' })
    expect(notes).toContain(
      `vit_gpt2 の revision を、データセットの前処理と同じ ${VIT_GPT2.revision} にしました。`,
    )
    expect(notes.join('\n')).not.toContain('正解の文の tokenizer')
    // 画像の前処理器がリビジョンを持たなければ, 部品に残った別のリビジョンを既定に戻す
    const unpinned: DatasetInfo = {
      ...CAPTION,
      inputs: [{ ...CAPTION.inputs[0]!, image_processor: { model: VIT_GPT2.model } }],
      target_tokenizer: { model: VIT_GPT2.model },
    }
    const reset = applyDatasetInputs(spec, unpinned, withText)
    expect(reset.spec.nodes.vit_gpt2!.params).toEqual({ model_name: VIT_GPT2.model })
    expect(reset.notes).toContain(
      'データセットの前処理は既定のリビジョンで読んだものなので、vit_gpt2 の revision を既定 (main) に戻しました。',
    )
  })

  const WAV2VEC = { model: 'facebook/wav2vec2-base-960h', revision: 'd'.repeat(40) }

  /** 同梱の例 pretrained_speech_to_text_ctc と同じ形の定義 (学習済みの wav2vec 2.0 をそのまま置く) */
  function ctcSpec(): Spec {
    return {
      ...emptySpec(),
      inputs: { input_values: { shape: [2, 160000] } },
      nodes: {
        wav2vec: {
          unit: ctc.name,
          params: { model_name: WAV2VEC.model },
          inputs: { input_values: 'input_values' },
        },
      },
      outputs: { logits: 'wav2vec:logits' },
    }
  }

  /** 波形と正解の文の組のデータセット (特徴の抽出と正解の tokenizer は同じ CTC のモデル) */
  const CTC_SPEECH: DatasetInfo = {
    path: '/data/speech',
    inputs: [
      { name: 'input_values', shape: [4, 80000], dtype: 'float32', feature_extractor: WAV2VEC },
    ],
    task: null,
    target: 'text',
    target_kind: 'text',
    target_tokenizer: WAV2VEC,
    outputs: 32,
  }

  it('CTC の文字起こしでも, 特徴の抽出と正解の tokenizer が集まるノードを 1 度だけそろえる', () => {
    const { spec, notes } = applyDatasetInputs(ctcSpec(), CTC_SPEECH, withText)
    expect(spec.nodes.wav2vec!.params).toEqual({
      model_name: WAV2VEC.model,
      revision: WAV2VEC.revision,
    })
    expect(spec.inputs.input_values!.shape).toEqual([4, 80000])
    expect(Object.keys(spec.inputs)).toEqual(['input_values'])
    expect(notes).toContain(
      `wav2vec の revision を、データセットの前処理と同じ ${WAV2VEC.revision} にしました。`,
    )
    expect(notes.join('\n')).not.toContain('正解の文の tokenizer')
    expect(notes).toContain(
      '出力 logits の語彙の数は、学習済みのモデルを読む wav2vec が決めます。正解の文の語彙の数 32 と同じかは、問題を選んで保存するときに確かめます。',
    )
    // 入力の前処理が無くても, 正解の tokenizer で文を出すノードをそろえる
    const other = ctcSpec()
    other.nodes.wav2vec!.params = { model_name: 'facebook/wav2vec2-large-960h' }
    const textOnly = applyDatasetInputs(
      other,
      { ...CTC_SPEECH, inputs: [{ name: 'input_values', shape: [4, 80000], dtype: 'float32' }] },
      withText,
    )
    expect(textOnly.spec.nodes.wav2vec!.params).toEqual({
      model_name: WAV2VEC.model,
      revision: WAV2VEC.revision,
    })
    expect(textOnly.notes).toContain(
      `wav2vec の model_name を、正解の文の tokenizer と同じ ${WAV2VEC.model} にしました。`,
    )
  })

  it('入力の前処理と正解の tokenizer が食い違えば, 入力の前処理に合わせて知らせる', () => {
    const translation = applyDatasetInputs(
      translationSpec(),
      { ...TRANSLATION, target_tokenizer: { model: 'Helsinki-NLP/opus-mt-en-jap' } },
      withText,
    )
    expect(translation.spec.nodes.marian!.params!.model_name).toBe(OPUS.model)
    expect(translation.notes).toContain(
      `正解の文の tokenizer (Helsinki-NLP/opus-mt-en-jap) と入力の前処理 (${OPUS.model} ${OPUS.revision}) が別のモデルかリビジョンなので、marian は入力の前処理に合わせました。データの分析の段階で、2 つを同じモデルの同じリビジョンにしてデータセットを書き出し直してください。`,
    )
    const caption = applyDatasetInputs(
      captionSpec(),
      { ...CAPTION, target_tokenizer: { ...VIT_GPT2, revision: 'c'.repeat(40) } },
      withText,
    )
    expect(caption.spec.nodes.vit_gpt2!.params!.revision).toBe(VIT_GPT2.revision)
    expect(caption.notes.join('\n')).toContain(
      'と入力の前処理 (nlpconnect/vit-gpt2-image-captioning ' +
        `${VIT_GPT2.revision}) が別のモデルかリビジョンなので、vit_gpt2 は入力の前処理に合わせました。`,
    )
  })
})

describe('applyDatasetInputs (数値の配列)', () => {
  /** 同梱の例 field_to_field_2d の入力と, 出す形を決めるノード (16 × 16 の 1 チャンネルを出す) */
  const field: Spec = {
    ...emptySpec(),
    inputs: { x: { shape: [4, 1, 16, 16] } },
    nodes: {
      enc: {
        unit: 'nn.Conv2d',
        params: { in_channels: 1, out_channels: 8, kernel_size: 3 },
        inputs: 'x',
      },
      head: {
        unit: 'nn.Conv2d',
        params: { in_channels: 8, out_channels: 1, kernel_size: 1 },
        inputs: 'enc',
      },
      up: { unit: 'nn.Upsample', params: { size: [16, 16] }, inputs: 'head' },
    },
    outputs: { y: 'up' },
  }
  const itemAt = (owner: string, param: string, index: number): TemplatePlace => ({
    kind: 'item',
    owner,
    key: [param, index],
    scale: 1,
  })
  const places: Places = {
    channels_in: [inputAt('x', 1), paramAt('enc', 'in_channels')],
    channels_out: [paramAt('head', 'out_channels')],
    height: [itemAt('up', 'size', 0)],
    width: [itemAt('up', 'size', 1)],
  }

  /** 8 × 8 の 1 チャンネルから, 12 × 16 の 2 チャンネルを出すデータセット (形に合うテンプレートは field_to_field_2d) */
  const finer: DatasetInfo = {
    path: '/data/heat',
    inputs: [{ name: 'x', shape: [4, 1, 8, 8], dtype: 'float32', dataset_shape: [null, 1, 8, 8] }],
    task: 'regression',
    target: 'target',
    target_kind: 'array',
    outputs: 2,
    array: {
      input_shape: [1, 8, 8],
      target_shape: [2, 12, 16],
      example: 'field_to_field_2d',
      values: { channels_in: 1, channels_out: 2, height: 12, width: 16 },
    },
  }

  it('並びの 1 つの要素を書き換えた場所は, 引数の名前と何番目かで知らせる', () => {
    const adapted = {
      name: 'field_to_field_2d',
      spec: {
        ...field,
        nodes: { ...field.nodes, up: { ...field.nodes.up!, params: { size: [32, 24] } } },
      },
      args: [{ name: 'height', before: 16, after: 32, places: [itemAt('up', 'size', 0)] }],
    }
    const { notes } = applyDatasetInputs(field, finer, units, adapted)
    expect(notes).toContain(
      'テンプレートの引数 height を 16 から 32 にしました (up の size の 1 番目)。',
    )
  })

  it('形に合うテンプレートのままなら, ML-ModelControl が求めた値でチャンネル数と出す大きさを書き換える', () => {
    const { spec, notes, values } = viaTemplate('field_to_field_2d', field, places, finer)
    expect(values).toEqual({ channels_in: 1, channels_out: 2, height: 12, width: 16 })
    expect(spec.inputs.x!.shape).toEqual([4, 1, 8, 8])
    expect(spec.nodes.head!.params).toMatchObject({ out_channels: 2 })
    expect(spec.nodes.up!.params).toMatchObject({ size: [12, 16] })
    expect(notes).toContain(
      'テンプレートの引数 channels_out を 1 から 2 にしました (head の out_channels)。',
    )
    expect(notes).toContain(
      'テンプレートの引数 height を 16 から 12 にしました (up の size の 1 番目)。',
    )
    expect(notes).toContain('テンプレートの引数 width は 16 のままです (up の size の 2 番目)。')
  })

  it('形に合うテンプレートでないテンプレートと, 形に合うテンプレートが無いときは, 引数を今の値のままにして理由を伝える', () => {
    const other = viaTemplate('unet_segmentation', field, places, finer)
    expect(other.values).toEqual({})
    expect(other.notes).toContain(
      'データセットの配列の形に合うテンプレートは field_to_field_2d なので、テンプレート unet_segmentation の引数は今の値のままです。',
    )
    const none: DatasetInfo = {
      ...finer,
      array: {
        input_shape: [1, 8, 8],
        target_shape: [1, 32],
        example: null,
        values: null,
        note: '入力の空間は 2 次元、正解の空間は 1 次元で、次元の数が違うので、形に合うテンプレートがありません。',
      },
    }
    const gap = viaTemplate('field_to_field_2d', field, places, none)
    expect(gap.values).toEqual({})
    expect(gap.notes).toContain(
      '入力の空間は 2 次元、正解の空間は 1 次元で、次元の数が違うので、形に合うテンプレートがありません。テンプレート field_to_field_2d の引数は今の値のままです。',
    )
  })

  it('テンプレートを使わない定義には, 正解の配列の形を出力の形として知らせ, 形に合うテンプレートか無い理由を添える', () => {
    const own: Spec = { ...emptySpec(), nodes: { ...field.nodes } }
    const { notes } = applyDatasetInputs(own, finer, units)
    expect(notes).toContain(
      '正解の配列は 1 件が [2, 12, 16] (チャンネル数 2) の形です。出力の形は、件数の次元の後ろにこの形を続けたものにしてください。',
    )
    expect(notes).toContain('この形に合うテンプレートは field_to_field_2d です。')
    expect(notes.join('')).not.toContain('最後の部品の引数に手で入れてください')
    const none: DatasetInfo = {
      ...finer,
      array: {
        ...finer.array!,
        example: null,
        values: null,
        note: '形に合うテンプレートがありません。',
      },
    }
    expect(applyDatasetInputs(own, none, units).notes).toContain(
      '形に合うテンプレートがありません。',
    )
  })

  it('入れた結果の頭には, 出力の値の数の代わりに正解の形を出す', () => {
    expect(datasetSummary(finer)).toBe(
      'データセットから入れました: 入力 x [4, 1, 8, 8]、タスク regression、正解 target (array)、正解の形 [2, 12, 16]。',
    )
  })
})
