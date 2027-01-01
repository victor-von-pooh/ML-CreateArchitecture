// データセット (ML-EDA の model_inputs) の入力と出す値の数を, 定義に入れる

import { baseBodies, baseNotice, fillBase, type BaseLayer, type BaseNotice } from './baseModel'
import { bodyShapeKnown, fitBodyWidths } from './bodyWidths'
import {
  hasParam,
  inputReaders,
  parseRef,
  renameItem,
  specWires,
  type InputDef,
  type Spec,
  type UnitSpec,
} from './graph'
import { STAGE_NAMES } from './stage'
import type { InferredShapes } from './subgraph'

/** データセットの入力 (形はバッチの次元を例の大きさにしたもの. dataset_shape は決まらない次元が null の形) */

/** 文の入力に部品の無い定義から入力と出力を作ったときの通知 (head を置かない) */
export const TEXT_HEAD_NOTE =
  '入力は文の単語の番号なので、全結合の head は置いていません。「開く」の同梱の例から lstm_classifier を開き、もう一度入力と出力を作ってください。'

/**
 * 自前の語彙で番号にした文の入力で, 問題の設定の作り方が学習済みの重みを元に学ぶときの通知
 * (lstm_classifier を勧めない). 学習済みのモデルは自前の語彙の番号を読めないので, データの分析の
 * 段階で文を学習済みのモデルの tokenizer で書き出し直す案内にする. 手順の名前は ML-EDA の手順の名前
 *
 * @param label - 作り方の名前 (ML-Quest の作り方の選択肢の名前)
 * @param example - 書き出し直したときに勧める同梱の例の名前 (ML-Quest が決める. 無ければ null)
 */
export function textBasedNote(label: string, example: string | null = null): string {
  const after = example
    ? `書き出し直すと、学習済みのモデルを読むテンプレート ${example} を勧めます。`
    : ''
  return `作り方が「${label}」ですが、データセットの文は「語彙の作成とトークン化」で番号にしてあります。学習済みのモデルはこの番号を読めません。${STAGE_NAMES.data}の段階で、文の前処理を「学習済みのモデルの tokenizer でトークン化」に替えて書き出し直してください。${after}`
}

/**
 * 学習済みのモデルの tokenizer で番号にした文の入力で, 部品の無い定義から入力と出力を作ったときの
 * 通知 (head を置かない). 作り方が学習済みの重みを元に学ぶなら勧める例を開く案内にし, 一から学習
 * なら作り方を変える案内にする (一から学習のテンプレートは tokenizer の 2 つの入力を読まないため)
 *
 * @param model - tokenizer のモデルの名前
 * @param based - 作り方が学習済みの重みを元に学ぶか
 * @param example - 勧める同梱の例の名前 (無ければ null)
 */
export function pretrainedTextNote(model: string, based: boolean, example: string | null): string {
  const head = `入力は学習済みのモデル ${model} の tokenizer の番号なので、全結合の head は置いていません。`
  if (!based)
    return `${head}この番号は学習済みのモデルでしか読めません。${STAGE_NAMES.problem}の段階で、作り方を学習済みの重みを元に学ぶもの (頭だけ学習など) に変えてください。`
  return example
    ? `${head}「開く」の同梱の例から ${example} を開き、もう一度入力と出力を作ってください。`
    : `${head}左の一覧から学習済みのモデルを読む hf の部品を置き、input_ids と attention_mask をつないでください。`
}

/** torchvision のモデルを名前で作る部品 (3 チャンネルの画像を読む) */
const TV_MODEL_UNIT = 'tv.Model'

/**
 * 3 チャンネルでない画像の入力を tv.Model に直につないだときの通知.
 * tv.Model の最初の層は 3 チャンネルを読むので, 学習の前に形の推定で止まるため
 *
 * @param node - tv.Model のノードの名前
 * @param input - 入力の名前
 * @param channels - 入力のチャンネル数
 */
export function tvChannelsNote(node: string, input: string, channels: number): string {
  return `${node} (tv.Model) は 3 チャンネルの画像を読みますが、入力 ${input} は ${channels} チャンネルです。${STAGE_NAMES.data}の段階で、画像の前処理に「RGB への変換」を足してデータセットを書き出し直してください。`
}

export interface DatasetInput {
  name: string
  shape: number[]
  dtype: string
  dataset_shape?: (number | null)[]
  /** 文の語の番号の入力の語彙の大きさ (語の番号の上限 + 1. 文でなければ無い) */
  vocabulary?: number | null
  /** 学習済みのモデルの tokenizer で番号にした文の入力 (input_ids) の, tokenizer のモデルの名前と revision */
  tokenizer?: PretrainedSource | null
  /** 学習済みのモデルの feature extractor で特徴を取り出した音声の入力の, feature extractor のモデルの名前と revision */
  feature_extractor?: PretrainedSource | null
  /** 学習済みのモデルの画像の前処理器で書き出した画像の入力 (pixel_values) の, 前処理器のモデルの名前と revision */
  image_processor?: PretrainedSource | null
}

/** 入力にかけた学習済みのモデルの前処理 (ML-EDA の model_inputs の tokenizer, feature_extractor, image_processor のどれか) */
export interface PretrainedSource {
  model: string
  revision?: string | null
}

/** 表の生成の符号化した行の幅と内訳 (ML-Quest の table_encoding) */
export interface TableWidth {
  width: number
  /** 数の列の数 (1 ずつ) */
  numbers: number
  /** 種類の列の数 */
  categories: number
  /** 種類の列の値の種類の数の和 */
  values: number
  /** 学習に使う列の数 */
  columns: number
  /** 問題の設定の名前 */
  problem?: string | null
}

/** クラスタリングの符号化した行の幅と内訳 (ML-EDA の describe_groups. ML-Fathom の群の要約と同じ数え方) */
export interface GroupWidth {
  /** 符号化した行の幅 (入力 x の幅) */
  width: number
  /** 数の列の数 (1 ずつ) */
  numbers: number
  /** 種類の列の数 */
  categories: number
  /** 種類の列の値の種類の数の和 */
  values: number
  /** 群を作る列の数 */
  columns: number
  /** 問題の設定の名前 */
  problem?: string | null
}

/** ランキングの学習用のユーザーとアイテムの数と決め方 (ML-Quest の rank_encoding) */
export interface RankSize {
  /** 学習用のユーザーの数 (入力 user の大きさ) */
  users: number
  /** 学習用のアイテムの数 (入力 item の大きさ) */
  items: number
  /** 分割の名前から反応の行の数 (時刻の順に分けたもの) */
  rows: Record<string, number>
  /** プロジェクトの config の検証用の割合 (書いていなければ無い. 学習のスクリプトの既定) */
  valid?: number | null
  /** プロジェクトの config のテスト用の割合 (書いていなければ無い. 学習のスクリプトの既定) */
  test?: number | null
  /** 除いた行の通知 */
  notes?: string[]
  /** 問題の設定の名前 */
  problem?: string | null
}

/** 異常の検知の入力と出力の幅 (学習に使う列の数) と決め方 */
export interface AnomalyWidth {
  /** 学習に使う列の数 (正解の列と行の id の列は数えない) */
  columns: number | null
  /** 異常の正解の列 (正解の無い表は無い) */
  target?: string | null
  /** 問題の設定の度合いの決め方 (autoencoder か distance. 問題の設定を渡していなければ無い) */
  score?: string | null
  /** 問題の設定の名前 */
  problem?: string | null
}

/** 効果の見積もりの入力 x の幅 (処置の列を除いた学習に使う列の数) と数えない列 */
export interface UpliftWidth {
  /** 学習に使う列の数 (処置の列, 結果の列と行の id の列は数えない) */
  columns: number | null
  /** 結果の列 (データセットの目的変数の列) */
  outcome?: string | null
  /** 問題の設定の処置の列 (問題の設定を渡していないか答えていなければ無い) */
  treatment?: string | null
  /** 問題の設定の行の id の列 (問題の設定を渡していないか答えていなければ無い) */
  id?: string | null
  /** 問題の設定の名前 */
  problem?: string | null
}

/** 価格の最適化の入力 x の幅 (商品の特徴の列と値段の列の数) と列の名前 */
export interface PriceWidth {
  /** 特徴の列と値段の列の数 (売れた数, 原価, 商品の id と行の id の列は数えない) */
  columns: number | null
  /** 値段の列 (入力の最後の列. 分からなければ無い) */
  price?: string | null
  /** 売れた数の列 (データセットの目的変数の列) */
  units?: string | null
  /** 原価の列 (無いか分からなければ無い) */
  cost?: string | null
  /** 商品の id の列 (無いか分からなければ無い) */
  product?: string | null
  /** 行の id の列 (分からなければ無い) */
  id?: string | null
  /** 問題の設定の名前 */
  problem?: string | null
}

/** 需要の予測と発注の入力 x の幅 (学習に使う列の数), 数えない列と学ぶ分位点の水準 */
export interface DemandWidth {
  /** 学習に使う列の数 (日ごとの売れた数, 商品の id, 日付, 在庫の数と行の id の列は数えない) */
  columns: number | null
  /** 日ごとの売れた数の列 (分からなければ無い) */
  units?: string | null
  /** 商品の id の列 (分からなければ無い) */
  product?: string | null
  /** 日付の列 (分からなければ無い) */
  date?: string | null
  /** 在庫の数の列 (無いか分からなければ無い) */
  stock?: string | null
  /** 行の id の列 (分からなければ無い) */
  id?: string | null
  /** 学ぶ分位点の水準 (出力 quantiles の列の順. 問題の設定を渡していないか読めなければ無い) */
  levels?: number[] | null
  /** 水準をどこから読んだか (config は学習の設定, problem は問題の設定) */
  levels_from?: string | null
  /** 水準の決め方の通知 (学習の設定と問題の設定の水準の数の食い違いなど) */
  notes?: string[]
  /** 問題の設定の名前 */
  problem?: string | null
}

/** 数値の配列のデータセットの形と, 形に合うテンプレート (ML-Quest の array_model_example と ML-ModelControl の array_values が決める) */
export interface ArrayFit {
  /** 1 件の入力の形 (チャンネル, 空間...) */
  input_shape: number[]
  /** 1 件の正解の形 (チャンネル, 空間...) */
  target_shape: number[]
  /** 形に合うテンプレート (合うものが無ければ無い) */
  example?: string | null
  /** テンプレートの引数の名前ごとの, 形から求めた値 (テンプレートが無いか, 値を求められなければ無い) */
  values?: Record<string, number> | null
  /** 形に合うテンプレートが無い理由か, 値を求められなかった理由の案内 */
  note?: string | null
}

/** バックエンドが ML-EDA の model_inputs から返す値 */
export interface DatasetInfo {
  path: string
  inputs: DatasetInput[]
  task?: string | null
  target?: string | null
  classes?: unknown[] | null
  /** 正解の種類 (ファイルの組の mask, point_cloud と, 正解の文の手順で書き出したものの text など. 列の正解は null) */
  target_kind?: string | null
  /** 正解の文を番号にした tokenizer のモデルの名前と revision (正解の文の手順の無いデータセットは無い) */
  target_tokenizer?: PretrainedSource | null
  /** 出す値の数 (正解が文なら, 1 つの位置に出す値の数の語彙の数) */
  outputs?: number | null
  /** 正解が数値の配列のデータセットの, 入力と正解の形と, 形に合うテンプレートの引数の値 (他は無い) */
  array?: ArrayFit | null
  /** 表の生成の問題の設定で, 入力と出力の幅にした符号化した行の幅 (他は無い) */
  table?: TableWidth | null
  /** ランキングの問題の設定で, 入力 user と item の大きさにした学習用のユーザーとアイテムの数 (他は無い) */
  rank?: RankSize | null
  /** クラスタリングの問題の設定で, 入力 x の幅にした符号化した行の幅 (他は無い) */
  group?: GroupWidth | null
  /** 異常の検知のデータセットで, 入力と出力の幅にした学習に使う列の数と度合いの決め方 (他は無い) */
  anomaly?: AnomalyWidth | null
  /** 効果の見積もりのデータセットで, 入力 x の幅にした学習に使う列の数と数えない列 (他は無い) */
  uplift?: UpliftWidth | null
  /** 価格の最適化のデータセットで, 入力 x の幅にした特徴の列と値段の列の数と列の名前 (他は無い) */
  price?: PriceWidth | null
  /** 需要の記録のデータセットで, 入力 x の幅にした学習に使う列の数, 数えない列と学ぶ水準 (他は無い) */
  demand?: DemandWidth | null
  /** 問題の設定の作り方が学習済みの重みを元に学ぶ (頭だけ, 一部, 全体の微調整) なら, 作り方の値と名前 (他は無い) */
  based?: { value: string; label: string; text_example?: string | null } | null
  /** 問題の設定で選んだ, 元にする公開のモデルと層 (記録が無いか, 使わない問題は無い) */
  base?: BaseLayer | null
  /**
   * 入力の名前から, 骨組みがデータセットの入力の最後の次元に足す数 (ML-Quest の約束の入力の offset.
   * 効果の見積もりの S-learner の処置の列の 1. 足さない入力は無い)
   */
  offsets?: Record<string, number>
}

/** 入れた結果 (定義と, 知らせる文) */
export interface DatasetApplied {
  spec: Spec
  notes: string[]
  /**
   * 戻ってやり直す段階 (文の入力で, 作り方と文の番号の付け方が合わないとき. 問題の設定で作り方を
   * 変えるか, データの分析で文を書き出し直す)
   */
  backTo?: 'problem' | 'data'
}

/**
 * テンプレートの書き換える場所 (API の TemplatePlace. 種類 input は入力の形の軸, param はノードの引数,
 * shape はノードの引数 shape の要素, item はノードの引数の並びの 1 つの要素で鍵は [引数の名前, 番号])
 */
export interface TemplatePlace {
  kind: string
  owner: string
  key: number | string | [string, number]
  /** 倍率 (値 × 倍率を書く) */
  scale: number
}

/** テンプレートのままの定義のテンプレートと, 書き換える引数ごとの今の値と場所 (API の TemplateMatch) */
export interface TemplateMatch {
  name: string
  args: { name: string; value: number; places: TemplatePlace[] }[]
}

/** テンプレートを書き換えた結果 (spec は書き換えた定義. args は渡した引数ごとの前と後の値と場所. notes は値を決めなかった通知) */
export interface TemplateApplied {
  name: string
  spec: Spec
  args: { name: string; before: number; after: number; places: TemplatePlace[] }[]
  notes?: string[]
}

/** データセットから決めたテンプレートの引数の値と, 決めなかった引数の通知 */
export interface TemplateValues {
  values: Record<string, number>
  notes: string[]
}

/** テンプレートの, データセットの出す値の数にする引数 (入力の形の軸に書く引数は, 入力の大きさで決める) */
const OUTPUT_ARGS: Record<string, string> = {
  unet_segmentation: 'classes',
  point_cloud_predictor: 'points_out',
  point_cloud_classifier: 'classes',
}

/** テンプレートの, 学ぶ分位点の水準の数にする引数 */
const LEVELS_ARGS: Record<string, string> = { tabular_demand: 'levels' }

/** テンプレートの, データの幅でない入力の軸の引数 (GAN の生成器の雑音の幅. データセットから決めない) */
const NOT_DATA_ARGS: Record<string, string[]> = { gan_generator: ['noise'] }

/** テンプレートの, データセットの 1 行の幅 (2 次元の入力 1 つの 2 番目の大きさ) にする, 入力の軸でない引数 */
const ROW_WIDTH_ARGS: Record<string, string> = { gan_generator: 'features' }

/** データセットの出す値の数を使わないテンプレートと, 出力の大きさの決まり */
const OUTPUT_RULES: Record<string, string> = {
  vae: '出力 recon は入力と同じ幅で、mu と logvar は潜在の幅',
  tabular_autoencoder: '出力 recon は入力を作り直すので入力と同じ幅',
  diffusion_denoiser: '出力 noise は入力 x に加えたノイズなので入力 x と同じ幅',
  gan_discriminator: '出力 logit は本物らしさを表す 1 つの値',
  gan_generator: '出力 fake は生成する行なので 1 行の幅',
  contrastive_encoder: '出力 embedding は埋め込みの幅で、similarity は行どうしの類似度',
  policy_value: '出力 logits は行動の数 (データセットから決めない) で、value は 1 つの値',
}

/** クラスタリングの出力の大きさを変えない通知 */
const GROUP_OUTPUT_NOTE =
  '出力 embedding は埋め込みの幅 (定義で決める) で、similarity は行どうしの類似度の表なので、出力の大きさは変えていません。'

/** テンプレートの引数の名前の表 (ML-ModelControl の ARG_NAMES を /api/names の args で受け取る) */
export type ArgNames = Readonly<Record<string, string>>

/** 通知に出す引数の名前と意味 (名前の表に無い引数は名前だけ) */
function argText(name: string, argNames: ArgNames): string {
  return Object.hasOwn(argNames, name) ? `${name} (${argNames[name]})` : name
}

/** 入力の最後の次元に足す数 (骨組みの約束の入力の offset. 無ければ 0) */
export function inputOffset(info: DatasetInfo, name: string): number {
  const offset = info.offsets?.[name]
  return typeof offset === 'number' && Number.isInteger(offset) && offset > 0 ? offset : 0
}

/**
 * 骨組みが読む入力の形にしたデータセットの入力 (約束の入力の offset を最後の次元に足す.
 * 効果の見積もりの S-learner は, 骨組みが処置の列を入力の終わりに足すので学習に使う列の数 + 1)
 */
export function contractInputs(info: DatasetInfo): DatasetInfo {
  if (!info.inputs.some((item) => inputOffset(info, item.name) > 0)) return info
  const widened = (shape: number[], offset: number) =>
    shape.length > 1 ? [...shape.slice(0, -1), shape.at(-1)! + offset] : shape
  return {
    ...info,
    inputs: info.inputs.map((item) => {
      const offset = inputOffset(info, item.name)
      if (offset === 0) return item
      const last = item.dataset_shape?.at(-1)
      return {
        ...item,
        shape: widened(item.shape, offset),
        dataset_shape:
          item.dataset_shape && typeof last === 'number' && item.dataset_shape.length > 1
            ? [...item.dataset_shape.slice(0, -1), last + offset]
            : item.dataset_shape,
      }
    }),
  }
}

/**
 * テンプレートの書き換える引数の値をデータセットから決める
 *
 * 入力の形の軸に書く引数は, 同じ名前のデータセットの入力 (定義の入力とデータセットの入力が
 * 1 つずつなら名前の違う入力) のその軸の大きさ (データセットで決まらない軸と, 次元の数が
 * テンプレートの入力と違う入力からは決めない). GAN の生成器の雑音の幅 (noise) はデータの幅でないので
 * 決めず, 出す 1 行の幅 (features) をデータセットの 2 次元の入力 1 つの幅にする.
 * unet_segmentation と point_cloud_classifier の classes, point_cloud_predictor の points_out は
 * 出す値の数,
 * tabular_demand の levels は学ぶ分位点の水準の数. 決めない引数は入れない (今の値のまま).
 * 入力の幅は, 骨組みの約束の入力の offset を足した幅 (contractInputs. tabular_uplift_s の
 * features は学習に使う列の数 + 処置の列の 1)
 */
export function templateValues(
  match: TemplateMatch,
  spec: Spec,
  given: DatasetInfo,
  argNames: ArgNames = {},
): TemplateValues {
  const info = contractInputs(given)
  const values: Record<string, number> = {}
  const notes: string[] = []
  const only =
    info.inputs.length === 1 && Object.keys(spec.inputs).length === 1 ? info.inputs[0]! : null
  const positive = (size: unknown): size is number =>
    typeof size === 'number' && Number.isInteger(size) && size > 0
  // 数値の配列のデータセットは, 形に合うテンプレートの引数を ML-ModelControl の array_values が求めた値にする
  // (計算はここに写さない). 形に合わないテンプレートは, 引数を今の値のままにする
  if (info.array) {
    const { example, values: sized, note } = info.array
    if (example === match.name && sized) {
      for (const arg of match.args) if (arg.name in sized) values[arg.name] = sized[arg.name]!
      return { values, notes }
    }
    notes.push(
      example && example !== match.name
        ? `データセットの配列の形に合うテンプレートは ${example} なので、テンプレート ${match.name} の引数は今の値のままです。`
        : `${note ?? ''}テンプレート ${match.name} の引数は今の値のままです。`,
    )
    return { values, notes }
  }
  for (const arg of match.args) {
    const place = arg.places.find((found) => found.kind === 'input')
    if (NOT_DATA_ARGS[match.name]?.includes(arg.name)) {
      notes.push(
        `テンプレートの引数 ${argText(arg.name, argNames)} はデータの幅でないので、データセットから決めずに今の ${arg.value} のままです。`,
      )
      continue
    }
    if (place) {
      const item = info.inputs.find((found) => found.name === place.owner) ?? only
      const axis = Number(place.key)
      const rank = spec.inputs[place.owner]?.shape?.length
      if (item && rank !== undefined && item.shape.length !== rank) {
        notes.push(
          `データセットの入力 ${item.name} ${shapeText(item.shape)} はテンプレートの入力 ${place.owner} と次元の数が違うので、` +
            `テンプレートの引数 ${argText(arg.name, argNames)} は今の ${arg.value} のままです。`,
        )
        continue
      }
      const size = item?.shape[axis]
      if (item && item.dataset_shape?.[axis] !== null && positive(size)) values[arg.name] = size
      continue
    }
    if (ROW_WIDTH_ARGS[match.name] === arg.name) {
      const row = info.inputs.length === 1 ? info.inputs[0]! : null
      if (row && row.shape.length === 2 && positive(row.shape[1])) values[arg.name] = row.shape[1]
      else {
        notes.push(
          `データセットの入力が 2 次元の 1 つでないので、テンプレートの引数 ${argText(arg.name, argNames)} は今の ${arg.value} のままです。`,
        )
      }
    }
    if (OUTPUT_ARGS[match.name] === arg.name && positive(info.outputs)) {
      values[arg.name] = info.outputs
    }
    const levels = info.demand?.levels?.length
    if (LEVELS_ARGS[match.name] === arg.name && positive(levels)) values[arg.name] = levels
  }
  return { values, notes }
}

/** 定義の名前を除いて同じ定義か (テンプレートの書き換えに送った定義と, 入れるときの定義を照らす) */
export function sameDefinition(first: Spec, second: Spec): boolean {
  return JSON.stringify({ ...first, name: '' }) === JSON.stringify({ ...second, name: '' })
}

/** 開いた同梱の例の定義 (開いたときのまま) と, 問題の設定で選んだモデルと層を入れたか */
export interface OpenedExample {
  spec: Spec
  filled: boolean
}

/**
 * 選んだモデルと層を入れてよい, 開いたときの定義 (無ければ null). 1 度入れた後は, 元に戻して
 * 開いたときの定義に戻った場合だけ入れ直す (使う人が例の値に書き直したノードを, 選んだ値に
 * 戻さないため)
 */
export function fillableExample(example: OpenedExample | null, current: Spec): Spec | null {
  if (!example || (example.filled && !sameDefinition(example.spec, current))) return null
  return example.spec
}

/** テンプレートの書き換えた場所を読み上げやすい文字にする */
function placeText(place: TemplatePlace): string {
  const times = place.scale > 1 ? ` (× ${place.scale})` : ''
  if (Array.isArray(place.key)) {
    const [param, index] = place.key
    return `${place.owner} の ${param} の ${index + 1} 番目${times}`
  }
  const order = typeof place.key === 'number' ? `${place.key + 1} 番目` : String(place.key)
  if (place.kind === 'input') {
    return `入力 ${place.owner} の形の ${order}`
  }
  if (place.kind === 'shape') return `${place.owner} の shape の ${order}${times}`
  return `${place.owner} の ${String(place.key)}${times}`
}

/** テンプレートを書き換えた通知 (書き換えたことと, 渡した引数ごとの前と後の値と場所. 決まらなかった値と変えない出力の通知) */
function templateNotes(template: TemplateApplied, info: DatasetInfo, argNames: ArgNames): string[] {
  const notes = [
    `定義がテンプレート ${template.name} のままなので、データに合わせる引数をテンプレートの書き換え ` +
      '(adapt_example) で書き換えました。関わるノードの引数と入力の形をそろえています。',
  ]
  const given = new Set(template.args.map((arg) => arg.name))
  for (const arg of template.args) {
    const places = arg.places.map((place) => placeText(place)).join('、')
    if (LEVELS_ARGS[template.name] === arg.name && info.demand?.levels) {
      const levels = info.demand.levels
      const reason =
        `学ぶ分位点の水準 (${levels.join(', ')}) の数 ${arg.after} (${levelsOrigin(info.demand)}。` +
        '水準ごとに 1 つの値)'
      const output = Object.keys(template.spec.outputs).join('、')
      notes.push(
        arg.before === arg.after
          ? `出力 ${output} の値の数は、${reason} のままです (テンプレートの引数 ${arg.name}: ${places})。`
          : `出力 ${output} の値の数を、${reason} にしました ` +
              `(テンプレートの引数 ${arg.name} を ${arg.before} から ${arg.after} に: ${places})。`,
      )
      continue
    }
    notes.push(
      arg.before === arg.after
        ? `テンプレートの引数 ${argText(arg.name, argNames)} は ${arg.after} のままです (${places})。`
        : `テンプレートの引数 ${argText(arg.name, argNames)} を ${arg.before} から ${arg.after} にしました (${places})。`,
    )
  }
  notes.push(...(template.notes ?? []))
  // 決まらなかった出す値の数と水準の数
  const levelsArg = LEVELS_ARGS[template.name]
  if (levelsArg && !given.has(levelsArg)) {
    notes.push(
      '学ぶ分位点の水準の数は問題が決めるので、出力の値の数は変えていません。' +
        '需要の予測と発注の問題を選び、保存先を確認してから入れ直すと、水準の数にします。',
    )
  }
  const outputArg = OUTPUT_ARGS[template.name]
  if (outputArg && !given.has(outputArg)) {
    notes.push('タスクを決めていないデータセットなので、出力の大きさは変えていません。')
  }
  // テンプレートの決まりのまま変えない出力
  if (info.price) {
    notes.push(
      '出力の値の数は変えていません (販売数の予測は 1 行に 1 つの値なので、テンプレートの 1 のまま使います)。',
    )
  } else if (info.rank) {
    notes.push(
      '出力 score はユーザーとアイテムの全ての組の点数の表なので、出力の大きさは変えていません。',
    )
  } else if (info.group) {
    notes.push(GROUP_OUTPUT_NOTE)
  } else if (info.uplift) {
    const outputs = Object.keys(template.spec.outputs)
    notes.push(
      `出力 ${outputs.join(' と ')} の値の数はテンプレートの 1 のままです。` +
        (outputs.length > 1
          ? '効果の見積もりの 2 つの出力は、どちらも 1 行に 1 つの値を出します。'
          : '結果の予測は 1 行に 1 つの値を出します。'),
    )
  } else if (
    OUTPUT_RULES[template.name] &&
    typeof info.outputs === 'number' &&
    !info.table &&
    !info.anomaly
  ) {
    // 表の生成と異常の検知は, 出す値の数が入力の幅と同じで, 初めの通知に決め方を出す
    notes.push(
      `データセットが決める出力の値の数 ${info.outputs} は使っていません。` +
        `テンプレート ${template.name} の出力の大きさは、テンプレートの決まりに従います。${OUTPUT_RULES[template.name]}。`,
    )
  }
  return notes
}

/** 部品の無い定義に置く, 出す値の数を決める全結合の部品 */
const HEAD_UNIT = 'nn.Linear'

/** 形を変える部品 (最初の次元を出す値の数にする. 点群の点の数など) */
const RESHAPE_UNIT = 'op.Reshape'

/** 部品の引数の既定値 (部品か引数が無ければ undefined) */
function paramDefault(units: Map<string, UnitSpec>, unit: string, name: string): unknown {
  return units.get(unit)?.params.find((param) => param.name === name)?.default ?? undefined
}

/** 入力か, それを使う入力元があるか */
function isUsed(spec: Spec, units: Map<string, UnitSpec>, name: string): boolean {
  return specWires(spec, units).some((wire) => wire.source === name)
}

/** 形を読み上げやすい文字にする */
function shapeText(shape: number[]): string {
  return `[${shape.join(', ')}]`
}

/**
 * 入力の形. データセットで決まらない次元 (バッチの次元を除く. 大きさの混ざる画像の高さと幅など) は,
 * 定義の入力が同じ次元の数の形を持てばその値のままにする
 */
function mergedShape(
  item: DatasetInput,
  before: InputDef | undefined,
): { shape: number[]; kept: boolean } {
  const dims = item.dataset_shape
  const current = before?.shape
  if (
    !dims ||
    !current ||
    dims.length !== item.shape.length ||
    current.length !== item.shape.length
  ) {
    return { shape: item.shape, kept: false }
  }
  let kept = false
  const shape = item.shape.map((size, index) => {
    if (index === 0 || dims[index] !== null) return size
    kept = true
    return current[index]!
  })
  return { shape, kept }
}

/**
 * データセットに無いが残す入力の最初の次元をそろえる大きさ (バッチの次元)
 *
 * 定義の入力 (0 次元の値を除く) の最初の次元が全て同じで, そのうちの 1 つ
 * 以上がデータセットの入力と同じ名前の場合だけ, 最初の次元をバッチとみなし,
 * データセットの入力の最初の次元 (例の大きさ) を返す. 他 (最初の次元が違う
 * 入力がある, データセットの入力と同じ名前の入力が無い, データセットの入力の
 * 最初の次元がそろわない) は null (固定の形の値を変えないため)
 */
function batchSize(spec: Spec, info: DatasetInfo): number | null {
  const firsts = Object.values(spec.inputs).flatMap((value) =>
    value.shape && value.shape.length > 0 ? [value.shape[0]!] : [],
  )
  const sizes = new Set(info.inputs.map((item) => item.shape[0]))
  const [size] = sizes
  if (firsts.length === 0 || new Set(firsts).size !== 1 || sizes.size !== 1) return null
  const replaced = info.inputs.some((item) => (spec.inputs[item.name]?.shape?.length ?? 0) > 0)
  return replaced && typeof size === 'number' ? size : null
}

/** 出力の最後の形を変える部品 (op.Reshape) の最初の次元と, その前の out_features を出す値の数に合わせる */
function fitReshape(
  spec: Spec,
  units: Map<string, UnitSpec>,
  name: string,
  outputs: number,
): { spec: Spec; note: string } | null {
  const node = spec.nodes[name]
  const shape = node?.params?.shape
  if (!node || node.unit !== RESHAPE_UNIT || !Array.isArray(shape) || shape.length < 1) return null
  if (!shape.every((size) => typeof size === 'number' && Number.isInteger(size) && size > 0))
    return null
  const sources = specWires(spec, units).filter((wire) => wire.target === name)
  if (sources.length !== 1) return null
  const before = spec.nodes[sources[0]!.source]
  if (!before || !hasParam(units, before.unit, 'out_features')) return null
  const rest = (shape as number[]).slice(1)
  const features = outputs * rest.reduce((product, size) => product * size, 1)
  const reshaped = [outputs, ...rest]
  return {
    spec: {
      ...spec,
      nodes: {
        ...spec.nodes,
        [sources[0]!.source]: { ...before, params: { ...before.params, out_features: features } },
        [name]: { ...node, params: { ...node.params, shape: reshaped } },
      },
    },
    note: `${sources[0]!.source} の out_features を ${features}、${name} の shape を ${shapeText(reshaped)} にしました。`,
  }
}

/** 表の生成で, 入力と出力の幅をどう決めたかの文 */
export function tableWidthNote(table: TableWidth): string {
  const from = table.problem ? `問題 ${table.problem} は表の生成` : '表の生成の問題'
  return (
    `${from}なので、入力と出力の幅を、エンコード後の列数 ${table.width} にしました ` +
    `(数値の項目 ${table.numbers} は 1 列ずつ、カテゴリの項目 ${table.categories} は取りうる値の数の合計で ${table.values} 列。` +
    `項目の数 ${table.columns} ではありません)。`
  )
}

/** ランキングで, 入力 user と item の大きさをどう決めたかの文 */
export function rankSizeNote(rank: RankSize): string {
  const from = rank.problem ? `問題 ${rank.problem} はランキング` : 'ランキングの問題'
  const rates =
    typeof rank.valid === 'number' && typeof rank.test === 'number'
      ? `学習のプロジェクトの設定にある、検証用 ${rank.valid} とテスト用 ${rank.test}`
      : '学習のスクリプトの既定'
  const train = rank.rows.train ?? 0
  return (
    `${from}なので、入力 user の大きさを学習用のユーザーの数 ${rank.users} に、` +
    `item の大きさを学習用のアイテムの数 ${rank.items} にしました ` +
    `(時刻の順に分けた学習用の反応は ${train} 行。分ける割合は${rates}。` +
    '検証用とテスト用にだけ出るユーザーとアイテムは数えません)。'
  )
}

/** クラスタリングで, 入力 x の幅をどう決めたかの文 */
export function groupWidthNote(group: GroupWidth): string {
  const from = group.problem ? `問題 ${group.problem} はクラスタリング` : 'クラスタリングの問題'
  return (
    `${from}なので、入力 x の幅を、エンコード後の列数 ${group.width} にしました ` +
    `(数値の列 ${group.numbers} は 1 列ずつ、カテゴリの列 ${group.categories} は取りうる値の数の合計で ${group.values} 列。` +
    `クラスタリングする列の数 ${group.columns} ではありません)。`
  )
}

/**
 * 異常の検知で, 入力と出力の幅をどう決めたかの文 (自己符号化器と言うのは, 問題の設定の
 * 度合いの決め方が自己符号化器の場合だけ. 問題の設定が無いか決め方が未回答なら,
 * データセットの出す値の数の決まりとして知らせる)
 */
export function anomalyWidthNote(anomaly: AnomalyWidth): string {
  const autoencoder = anomaly.score === 'autoencoder'
  const from = anomaly.problem
    ? `問題 ${anomaly.problem} は異常の検知${autoencoder ? ' (オートエンコーダー)' : ''}`
    : '異常の検知のデータセット'
  const reason = autoencoder
    ? 'オートエンコーダーは入力を作り直すので、出力を入力と同じ幅にします'
    : `${anomaly.problem ? '異常スコアの決め方がまだ決まっていないので、' : ''}` +
      '出力の値の数は、データセットの決まり (異常の検知では学習に使う列の数) のままです'
  const target = anomaly.target ? `。正解ラベルの列 ${anomaly.target} は数えません` : ''
  return (
    `${from}なので、入力と出力の幅を、学習に使う列の数 ${anomaly.columns ?? '?'} にしました ` +
    `(${reason}${target})。`
  )
}

/**
 * 効果の見積もりで, 入力の幅と出力の大きさをどう決めたかの文 (入力に入れない列は, 初めての人にも
 * 分かるよう役を言葉で添える. 名前が分からない列は役だけ). offset は骨組みが入力の終わりに足す
 * 処置の列の数 (S-learner は 1, T-learner は 0)
 */
export function upliftWidthNote(uplift: UpliftWidth, offset = 0): string {
  const from = uplift.problem
    ? `問題 ${uplift.problem} は効果の見積もり`
    : '効果の見積もりのデータセット'
  const named = (role: string, name: string | null | undefined) => (name ? `${role} ${name}` : role)
  const skipped = [
    named('処置 (行動したかどうか。クーポンを配ったかなど) の列', uplift.treatment),
    named('結果 (行動の後にどうなったか。買ったかなど) の列', uplift.outcome),
    named('行を見分ける id の列', uplift.id),
  ].join('、')
  if (offset > 0) {
    const width = uplift.columns === null ? '?' : String(uplift.columns + offset)
    const treatment = named('処置の列', uplift.treatment)
    const rest = [
      named('結果 (行動の後にどうなったか。買ったかなど) の列', uplift.outcome),
      named('行を見分ける id の列', uplift.id),
    ].join('、')
    return (
      `${from}で、処置を入力に含めて 1 つのモデルで学ぶ方式 (S-learner) なので、入力の幅を ${width} にしました。` +
      `学習に使う列の数 ${uplift.columns ?? '?'} に、${treatment} の ${offset} 列を足した数です ` +
      '(学習のスクリプトが、処置の値の 1 か 0 を入力の最後の列に足します)。' +
      `入力に入れない列: ${rest}。` +
      '出力 (結果の予測) は 1 行に 1 つの値です。効果は、処置を 1 にした予測から 0 にした予測を引いて求めます。'
    )
  }
  return (
    `${from}なので、入力の幅を、学習に使う列の数 ${uplift.columns ?? '?'} にしました。` +
    `入力に入れない列: ${skipped}。` +
    '効果は処置したときとしないときの結果の差として学ぶので、処置と結果は入力に入れません。' +
    '効果の見積もりの 2 つの出力 (処置したときと、しないときの結果の予測) は、' +
    'どちらも 1 行に 1 つの値です。'
  )
}

/**
 * 価格の最適化で, 入力の幅をどう決めたかの文 (列は, 初めての人にも分かるよう役を言葉で添える.
 * 無い原価と商品の id の列は出さない. 名前の分からない列は役だけ)
 */
export function priceWidthNote(price: PriceWidth): string {
  const from = price.problem ? `問題 ${price.problem} は価格の最適化` : '価格の最適化のデータセット'
  const named = (role: string, name: string | null | undefined) => (name ? `${role} ${name}` : role)
  const width =
    price.columns === null
      ? '入力の幅はデータセットの入力の幅のままにしました (商品の特徴の列と値段の列を合わせた数)'
      : `入力の幅を、商品の特徴の列と値段の列を合わせた ${price.columns} 列にしました`
  const skipped = [
    named('販売数 (予測する値) の列', price.units),
    ...(price.cost
      ? [named('原価 (仕入れか作るのにかかる値段。利益の計算に使う) の列', price.cost)]
      : []),
    ...(price.product ? [named('商品の id (値段を選ぶ単位) の列', price.product)] : []),
    named('行を見分ける id の列', price.id),
  ].join('、')
  return (
    `${from}なので、${width}。` +
    `値段 (商品の売り値) の列${price.price ? ` ${price.price} ` : ''}は入力の最後の列です。` +
    `次の列は入力に入れません: ${skipped}。`
  )
}

/**
 * 需要の予測と発注で, 入力の幅をどう決めたかの文 (列は, 初めての人にも分かるよう役を言葉で
 * 添える. 無い在庫の数の列は出さない. 名前の分からない列は役だけ)
 */
export function demandWidthNote(demand: DemandWidth): string {
  const from = demand.problem
    ? `問題 ${demand.problem} は需要の予測と発注`
    : '需要の記録のデータセット'
  const named = (role: string, name: string | null | undefined) => (name ? `${role} ${name}` : role)
  const width =
    demand.columns === null
      ? '入力の幅はデータセットの入力の幅のままにしました'
      : `入力の幅を、学習に使う ${demand.columns} 列にしました`
  const skipped = [
    named('日ごとの販売数 (予測期間の合計が予測する値) の列', demand.units),
    named('商品の id (発注の数を決める単位) の列', demand.product),
    named('日付 (発注を決める日) の列', demand.date),
    ...(demand.stock ? [named('在庫の数 (発注の数から引く) の列', demand.stock)] : []),
    named('行を見分ける id の列', demand.id),
  ].join('、')
  return (
    `${from}なので、${width} ` +
    '(商品の特徴、過去の販売数のラグと移動平均、曜日などの列)。' +
    `次の列は入力に入れません: ${skipped}。`
  )
}

/** 学ぶ分位点の水準をどこから読んだかの文 */
function levelsOrigin(demand: DemandWidth): string {
  if (demand.levels_from === 'config') return '学習のプロジェクトの設定にある水準'
  return demand.problem ? `問題 ${demand.problem} の水準` : '問題の水準'
}

/** 需要の予測と発注の出力のつなぎ元からさかのぼる, 形を変えない部品 (テンプレート tabular_demand の softplus と累積和) */
const KEEP_SHAPE_UNITS = new Set(['nn.Softplus', 'op.CumSum'])

/**
 * 需要の予測と発注の出力 quantiles の値の数 (学ぶ分位点の水準の数) を, 出力のつなぎ元から
 * 形を変えない部品をさかのぼった最初の out_features に入れる. 水準が分からなければ変えずに知らせる
 */
function fitDemandOutputs(
  spec: Spec,
  units: Map<string, UnitSpec>,
  demand: DemandWidth,
): DatasetApplied {
  const notes: string[] = []
  const outputNames = Object.keys(spec.outputs)
  const levels = demand.levels ?? null
  if (!levels || levels.length === 0) {
    notes.push(
      '学ぶ分位点の水準の数は問題が決めるので、出力の値の数は変えていません。' +
        '需要の予測と発注の問題を選び、保存先を確認してから入れ直すと、水準の数にします。',
    )
    return { spec, notes }
  }
  const size = levels.length
  const reason =
    `学ぶ分位点の水準 (${levels.join(', ')}) の数 ${size} (${levelsOrigin(demand)}。` +
    '水準ごとに 1 つの値)'
  const output = outputNames.length === 1 ? outputNames[0]! : null
  let name = output ? parseRef(spec.outputs[output]!).name : null
  const seen = new Set<string>()
  while (name && spec.nodes[name] && KEEP_SHAPE_UNITS.has(spec.nodes[name]!.unit)) {
    if (seen.has(name)) break
    seen.add(name)
    const sources = specWires(spec, units).filter((wire) => wire.target === name)
    name = sources.length === 1 ? sources[0]!.source : null
  }
  const node = name ? spec.nodes[name] : undefined
  if (!output || !name || !node || !hasParam(units, node.unit, 'out_features')) {
    notes.push(
      `出力の値の数 ${size} (学ぶ分位点の水準 (${levels.join(', ')}) の数。${levelsOrigin(demand)}) は、` +
        '最後の部品の引数に手で入れてください。',
    )
    return { spec, notes }
  }
  const before = node.params?.out_features
  if (before === size) {
    notes.push(`出力 ${output} の値の数は、${reason} のままです (${name} の out_features)。`)
    return { spec, notes }
  }
  notes.push(
    `出力 ${output} の値の数を、${reason} にしました ` +
      `(${name} の out_features を ${String(before ?? '無し')} から ${size} に)。`,
  )
  return {
    spec: {
      ...spec,
      nodes: { ...spec.nodes, [name]: { ...node, params: { ...node.params, out_features: size } } },
    },
    notes,
  }
}

/** 異常の検知の距離に基づく度合いで, 何も変えない理由の文 */
export function anomalyDistanceNote(anomaly: AnomalyWidth): string {
  const from = anomaly.problem ? `問題 ${anomaly.problem} の` : '問題の'
  return (
    `${from}異常スコアの決め方が距離に基づく方法 (学習しない) なので、モデルの定義は必要ありません。` +
    '何も変えていません。'
  )
}

/** 入力の前処理 (tokenizer を先に. ML-EDA は 1 つの入力に 1 つだけを書く) */
function pretrainedSource(item: DatasetInput): PretrainedSource | null {
  return item.tokenizer ?? item.feature_extractor ?? item.image_processor ?? null
}

/** 部品の中で行うことのある, 学習済みのモデルの前処理 (データセットの入力の項目) */
type InnerStep = 'feature_extractor' | 'image_processor'

/**
 * 学習済みのモデルの前処理を中で行う部品から, 同じ前処理をかけるレシピの手順への表. バックエンドの
 * project.py の INNER_STEPS と同じにする
 */
const INNER_STEPS: ReadonlyMap<string, InnerStep> = new Map([
  ['hf.AudioFeatures', 'feature_extractor'],
  ['hf.ImageFeatures', 'image_processor'],
])

/** その手順と, 部品の中で行うときに代わりに使う手順 (レシピの op. project.py の REPLACED_STEPS と同じにする) */
const REPLACED_STEPS: Record<InnerStep, [string, string]> = {
  feature_extractor: ['pretrained_feature_extractor', 'fix_length'],
  image_processor: ['pretrained_image_processor', 'resize'],
}

/** 入力にかけた前処理のうち, その入力を読む部品が中でも行うもの (無ければ null) */
function repeatedStep(item: DatasetInput, unit: string): InnerStep | null {
  const step = INNER_STEPS.get(unit)
  return step && item[step] ? step : null
}

/**
 * 前処理をかけた入力を, 同じ前処理を中で行う部品が読むときの通知 (前処理が 2 度かかる所ごとに 1 つ).
 * 名前をそろえても直らず, 保存のときにバックエンドが同じことで断る (inner_findings)
 *
 * @param spec - 定義
 * @param info - データセットの入力
 * @param units - 部品の一覧
 * @param steps - レシピの手順の名前の表 (useStepNames)
 */
export function repeatedStepNotes(
  spec: Spec,
  info: DatasetInfo,
  units: Map<string, UnitSpec>,
  steps: Readonly<Record<string, string>>,
): string[] {
  const items = new Map(info.inputs.map((item) => [item.name, item]))
  return inputReaders(spec, units).flatMap(({ input, node }) => {
    const item = items.get(input)
    const { unit } = spec.nodes[node]!
    const step = item ? repeatedStep(item, unit) : null
    if (step === null) return []
    const [done, instead] = REPLACED_STEPS[step].map((op) =>
      Object.hasOwn(steps, op) ? steps[op]! : op,
    )
    return [
      `入力 ${input} は「${done}」をかけて書き出してありますが、${node} (${unit}) は同じ前処理を中で行います。` +
        `前処理が 2 度かかります。学習が途中で止まるか、違う特徴を読むことがあります。${STAGE_NAMES.data}の段階で、` +
        `「${done}」を「${instead}」に替え、データセットを書き出し直してください。`,
    ]
  })
}

/**
 * 学習済みの重みを名前とリビジョンで読むノード 1 つの model_name と revision を, データセットの
 * 前処理 1 つのモデルの名前とリビジョンにそろえる. 前処理がリビジョンを持たない (既定の
 * リビジョンで読んだ) ときは, 部品のリビジョンも部品の既定に戻す (前の定義の別のリビジョンが
 * 残ると, 前処理と重みが合わなくなるため)
 *
 * @param node - ノードの名前
 * @param current - ノード
 * @param source - データセットの前処理
 * @param words - 知らせる文で前処理を呼ぶ言葉 (「データセットの前処理」など)
 * @param units - 部品の一覧
 * @param notes - 知らせる文 (そろえた引数ごとに足す)
 * @returns そろえたノード (何も変えなければ null)
 */
function fillNode(
  node: string,
  current: Spec['nodes'][string],
  source: PretrainedSource,
  words: string,
  units: Map<string, UnitSpec>,
  notes: string[],
): Spec['nodes'][string] | null {
  const params: Record<string, unknown> = { ...current.params }
  const before = notes.length
  const named: [string, string][] = [['model_name', source.model]]
  if (source.revision) named.push(['revision', source.revision])
  for (const [param, value] of named) {
    if (!hasParam(units, current.unit, param) || params[param] === value) continue
    params[param] = value
    notes.push(`${node} の ${param} を、${words}と同じ ${value} にしました。`)
  }
  const fallback = paramDefault(units, current.unit, 'revision')
  if (
    !source.revision &&
    hasParam(units, current.unit, 'revision') &&
    params.revision !== undefined &&
    params.revision !== fallback
  ) {
    delete params.revision
    notes.push(
      `${words}は既定のリビジョンで読んだものなので、${node} の revision を既定${typeof fallback === 'string' ? ` (${fallback}) ` : ''}に戻しました。`,
    )
  }
  return notes.length > before ? { ...current, params: params as typeof current.params } : null
}

/**
 * 前処理をかけた入力の値をそのまま読む学習済みのモデルのノード (model_name を持つ部品) と, その前処理.
 * 文の番号とマスクを重ねる部品などを通ったつながりもたどる (inputReaders). 同じ前処理を中で行う
 * 部品は, 名前をそろえても使えないので含めない (repeatedStepNotes で書き出し直す案内を出す)
 *
 * @param spec - 入力を入れた後の定義
 * @param info - データセットの入力
 * @param units - 部品の一覧
 */
function pretrainedReaders(
  spec: Spec,
  info: DatasetInfo,
  units: Map<string, UnitSpec>,
): { name: string; source: PretrainedSource }[] {
  const items = new Map(info.inputs.map((item) => [item.name, item]))
  return inputReaders(spec, units).flatMap(({ input, node }) => {
    const item = items.get(input)
    const source = item ? pretrainedSource(item) : null
    const { unit } = spec.nodes[node]!
    return item && source && hasParam(units, unit, 'model_name') && !repeatedStep(item, unit)
      ? [{ name: node, source }]
      : []
  })
}

/** ノードの名前から, そのノードが読む入力にかけた前処理への表 (2 つ以上あれば後のもの) */
function nodeSources(
  spec: Spec,
  info: DatasetInfo,
  units: Map<string, UnitSpec>,
): Map<string, PretrainedSource> {
  return new Map(pretrainedReaders(spec, info, units).map(({ name, source }) => [name, source]))
}

/**
 * 後ろの部品の幅を合わせる元の, 学習済みのモデルのノードの名前 (前処理をかけた入力を読むものと,
 * 問題の設定で選んだモデルと層を入れるもの)
 *
 * @param spec - 入力を入れた後の定義
 * @param info - データセットの入力
 * @param units - 部品の一覧
 */
export function pretrainedBodies(
  spec: Spec,
  info: DatasetInfo,
  units: Map<string, UnitSpec>,
): string[] {
  const found = pretrainedReaders(spec, info, units).map(({ name }) => name)
  return [...new Set([...found, ...baseBodies(spec, info.base, units)])]
}

/**
 * 問題の設定で選んだモデルと層が, 今の定義に入っていないときの通知 (選んでいないか, 入っていれば null)
 *
 * @param opened - 開いたテンプレートの定義 (テンプレートから始めていなければ null)
 */
export function baseDifference(
  spec: Spec,
  info: DatasetInfo,
  units: Map<string, UnitSpec>,
  opened: Spec | null,
): BaseNotice | null {
  if (!info.base) return null
  return baseNotice(spec, info.base, nodeSources(spec, info, units), units, opened)
}

/** 学習済みのモデルの出力の形が分からず, 後ろの部品の幅を合わせられなかったときの通知 */
export function unknownWidthNote(node: string): string {
  return (
    `${node} の出力の形が分からないので、後ろの部品の幅 (num_features と in_features) が、` +
    `選んだ層の特徴の数に合っているかを確認していません。合っていなければ、学習は失敗します。` +
    `${node} のエラー (モデルの設定を取得できないなど) を直してから、もう一度「入力と出力を作る」を押してください。`
  )
}

/**
 * 学習済みの重みを読むノードの model_name と revision を, データセットの前処理のモデルの名前と
 * リビジョンにそろえる. 前処理は同じモデルの同じリビジョンの重みとしか合わず, 違うとエラーに
 * ならずに予測だけが悪くなるため. 入力にかけた前処理 (tokenizer, feature extractor,
 * 画像の前処理器) はその入力の値をそのまま読むノードに, 正解の文を番号にした tokenizer は定義の lengths でない最初の
 * 出力を出すノード (文を出すノード) にそろえる. 同じノードを入力の前処理で別のモデルか別の
 * リビジョンにそろえたときは, 正解の tokenizer では書き換えず, 2 つの前処理が食い違うことを知らせる
 *
 * @param spec - 入力を入れた後の定義
 * @param info - データセットの入力
 * @param units - 部品の一覧
 * @param notes - 知らせる文 (そろえた引数ごとに足す)
 */
function fillPretrained(
  spec: Spec,
  info: DatasetInfo,
  units: Map<string, UnitSpec>,
  notes: string[],
): Spec {
  const target = info.target_tokenizer ?? null
  const nodes = { ...spec.nodes }
  // 入力の前処理でそろえたノードと, その前処理
  const filled = new Map<string, PretrainedSource>()
  for (const { name, source } of pretrainedReaders(spec, info, units)) {
    filled.set(name, source)
    const next = fillNode(name, nodes[name]!, source, 'データセットの前処理', units, notes)
    if (next) nodes[name] = next
  }
  // 件ごとの長さ (lengths) は文の出力でないので除く (学習のスクリプトと同じ読み方)
  const first = Object.entries(spec.outputs).find(([key]) => key !== 'lengths')?.[1]
  const name = target && first ? parseRef(first).name : null
  const current = name ? nodes[name] : undefined
  if (target && name && current && hasParam(units, current.unit, 'model_name')) {
    const source = filled.get(name)
    if (
      source &&
      (source.model !== target.model || (source.revision ?? null) !== (target.revision ?? null))
    ) {
      const text = (item: PretrainedSource) =>
        item.revision ? `${item.model} ${item.revision}` : item.model
      notes.push(
        `正解の文の tokenizer (${text(target)}) と入力の前処理 (${text(source)}) が別のモデルかリビジョンなので、${name} は入力の前処理に合わせました。` +
          `${STAGE_NAMES.data}の段階で、2 つを同じモデルの同じリビジョンにしてデータセットを書き出し直してください。`,
      )
    } else {
      const next = fillNode(name, current, target, '正解の文の tokenizer ', units, notes)
      if (next) nodes[name] = next
    }
  }
  return { ...spec, nodes }
}

/**
 * データセットの入力と出す値の数を定義に入れる
 *
 * 入力: 名前, 形, 型をデータセットに合わせる (1 つずつで名前が違えば名前を
 * 変えて入力元も書き換える. 同じ名前は値の作り方と位置を残す. データセット
 * に無い入力は, つないでいなければ消し, つないでいれば残す. 残す入力の最初
 * の次元は, 定義の入力の最初の次元が全て同じならバッチとみなし, データ
 * セットの入力の最初の次元 (例の大きさ) にそろえる. データセットで
 * 決まらない次元は定義の値のまま). 入力に直につながる in_features の引数は
 * 入力の最後の次元, in_channels の引数は 3 次元以上の入力の 2 番目の次元
 * (チャンネル), num_embeddings の引数は文の語の番号の入力の語彙の大きさにする.
 * 問題の設定で選んだ公開のモデルと層 (info.base) は, 開いたテンプレート (opened) のままのノードに入れる
 * (入れずに違うままのときの通知は baseDifference). 学習済みのモデルの前処理 (tokenizer, feature extractor,
 * 画像の前処理器) をかけた入力の値をそのまま読む model_name と revision の引数は, 前処理のモデルの
 * 名前とリビジョンにする. その後ろの幅の引数は, 形の推定の結果 (inferred) があれば学習済みのモデルの
 * 出力に合わせる. 選んだ層を入れるノードの出力の形が分からなければ, 幅を確かめていないことを知らせる.
 * 3 チャンネルでない画像の入力に直につながる tv.Model には, RGB への変換を足す案内を出す.
 * 出す値の数: 部品の無い定義で入力が 2 次元なら全結合の head を置いて出力に
 * つなぎ, 出力が 1 つでつなぎ元が out_features か out_channels を持てばそれ
 * にする. つなぎ元が op.Reshape なら最初の次元とその前の out_features にする.
 * 表の生成の問題の設定 (info.table) では, 入力の列の次元と出す値の数が
 * 符号化した行の幅なので, その決め方を初めに知らせる. ランキングの問題の設定
 * (info.rank) では, 入力 user と item の大きさが学習用のユーザーとアイテムの数
 * なので, その決め方と除いた行の通知を初めに知らせる (出力は全ての組の
 * 点数の表なので大きさを変えない). クラスタリングの問題の設定 (info.group) では,
 * 入力 x の幅が符号化した行の幅なので, その決め方を初めに知らせる (出力は埋め込みと
 * 類似度の表なので大きさを変えない). 異常の検知のデータセット (info.anomaly)
 * では, 入力と出力の幅が学習に使う列の数なので, その決め方を初めに知らせる.
 * 問題の設定の度合いの決め方が距離に基づく度合いなら, モデルの定義が要らない
 * ことを知らせて何も変えない. 効果の見積もりのデータセット (info.uplift) では,
 * 入力の幅が処置の列を除いた学習に使う列の数 (S-learner は骨組みが処置の列を足すので + 1) なので,
 * その決め方を初めに知らせ,
 * 出力が 2 つ以上 (T-learner の treated と control) なら, それぞれのつなぎ元の
 * out_features を出す値の数にする. 価格の最適化のデータセット (info.price) では,
 * 入力の幅が特徴の列と値段の列の数なので, その決め方を初めに知らせ, 出力の値の数は
 * 変えない (売れた数の予測は常に 1 つの値で, テンプレート tabular_price の 1 のまま使うため).
 * 需要の記録のデータセット (info.demand) では, 入力の幅が学習に使う列の数なので, その決め方と
 * 水準の決め方の通知を初めに知らせ, 出力の値の数を学ぶ分位点の水準の数にする (出力の
 * つなぎ元から, 形を変えない softplus と累積和をさかのぼった out_features. 水準が分からなければ
 * 変えない).
 * 入力の形は, 骨組みの約束の入力の offset を最後の次元に足した形にする (contractInputs).
 * テンプレートのままの定義 (template. バックエンドが ML-ModelControl の adapt_example で書き換えた結果)
 * では, 書き換えた定義に入力を同じ決まりで入れ, 入力に直につながる引数と出す値の数をノードを
 * たどって決めずに, 書き換えた引数の前と後の値と場所を知らせる
 */
export function applyDatasetInputs(
  spec: Spec,
  raw: DatasetInfo,
  units: Map<string, UnitSpec>,
  template: TemplateApplied | null = null,
  argNames: ArgNames = {},
  inferred: InferredShapes | null = null,
  opened: Spec | null = null,
): DatasetApplied {
  // 入力の形は骨組みが読む形 (約束の入力の offset を最後の次元に足す)
  const given = contractInputs(raw)
  if (given.anomaly?.score === 'distance') {
    return { spec, notes: [anomalyDistanceNote(given.anomaly)] }
  }
  // テンプレートのままの定義は, テンプレートの入力と同じ名前のデータセットの入力だけを入れる (テンプレートの入力の
  // 名前は学習のスクリプトとの約束なので変えない)
  const skipped = template
    ? given.inputs.filter((item) => !(item.name in template.spec.inputs))
    : []
  const info =
    skipped.length > 0
      ? { ...given, inputs: given.inputs.filter((item) => !skipped.includes(item)) }
      : given
  const notes: string[] = info.table
    ? [tableWidthNote(info.table)]
    : info.rank
      ? [rankSizeNote(info.rank), ...(info.rank.notes ?? [])]
      : info.group
        ? [groupWidthNote(info.group)]
        : info.anomaly
          ? [anomalyWidthNote(info.anomaly)]
          : info.uplift
            ? [upliftWidthNote(info.uplift, inputOffset(info, info.inputs[0]?.name ?? ''))]
            : info.price
              ? [priceWidthNote(info.price)]
              : info.demand
                ? [demandWidthNote(info.demand), ...(info.demand.notes ?? [])]
                : []
  let next = spec
  // ノードと同じ名前の入力は作らない (入力元が入力を指すように変わるため)
  const clashes = info.inputs.filter((item) => item.name in spec.nodes)
  if (clashes.length > 0) {
    const listed = clashes.map((item) => item.name).join('、')
    notes.push(
      `ノード ${listed} がデータセットの入力と同じ名前なので、何も変えていません。ノードの名前を変えてから入れ直してください。`,
    )
    return { spec, notes }
  }
  const names = info.inputs.map((item) => item.name)
  // テンプレートのままの定義は, ML-ModelControl で書き換えた定義から始める
  if (template) {
    next = template.spec
    for (const item of skipped) {
      notes.push(
        `データセットの入力 ${item.name} はテンプレート ${template.name} の入力 ` +
          `(${Object.keys(template.spec.inputs).join('、')}) と名前が違うので、定義に入れていません ` +
          '(テンプレートの入力の名前は学習のスクリプトとの約束なので変えません)。',
      )
    }
  }

  // 1 つずつで名前が違えば, 名前を変える (入力元も書き換える)
  const current = Object.keys(next.inputs)
  const only = info.inputs.length === 1 ? info.inputs[0]! : null
  if (!template && only && current.length === 1 && current[0] !== only.name) {
    next = renameItem(next, current[0]!, only.name)
    notes.push(`入力 ${current[0]} の名前を ${only.name} にしました。`)
  }

  // データセットに無い入力は, つないでいなければ消す. 残す入力の最初の
  // 次元は, バッチとみなせればデータセットの入力にそろえる
  const batch = batchSize(next, info)
  const inputs: Record<string, InputDef> = {}
  for (const [name, value] of Object.entries(next.inputs)) {
    if (names.includes(name)) continue
    if (isUsed(next, units, name)) {
      const shape = value.shape
      if (batch !== null && shape && shape.length > 0 && shape[0] !== batch) {
        const aligned = [batch, ...shape.slice(1)]
        inputs[name] = { ...value, shape: aligned }
        notes.push(
          `入力 ${name} はデータセットにありませんが、つないでいるので残しました。` +
            `最初の次元 (バッチ) は例の大きさ ${batch} にしました (${shapeText(aligned)})。`,
        )
        continue
      }
      inputs[name] = value
      notes.push(`入力 ${name} はデータセットにありませんが、つないでいるので残しました。`)
    } else {
      notes.push(`データセットに無い入力 ${name} を消しました。`)
    }
  }

  // データセットの入力の形と型 (値の作り方と位置は残す)
  const shapes = new Map<string, number[]>()
  info.inputs.forEach((item, index) => {
    const before = next.inputs[item.name]
    const { shape, kept } = mergedShape(item, before)
    shapes.set(item.name, shape)
    if (kept) {
      notes.push(
        `入力 ${item.name} の次元のうち、データセットで決まらないものは定義の値のままにしました (${shapeText(shape)})。`,
      )
    }
    inputs[item.name] = {
      ...before,
      shape,
      dtype: item.dtype,
      ui: before?.ui ?? { x: 40, y: 160 + index * 120 },
    }
  })
  next = { ...next, inputs }

  // テンプレートのままの定義は, ノードをたどって引数を決めない (ML-ModelControl で書き換え済み)
  if (template)
    return { spec: next, notes: [...notes, ...templateNotes(template, given, argNames)] }

  // 入力に直につながる in_features を入力の最後の次元に, in_channels を
  // チャンネル (3 次元以上の入力の 2 番目の次元) に, num_embeddings を
  // 文の語彙の大きさ (埋め込みの表の行の数) に
  const vocabularies = new Map(
    info.inputs.flatMap((item) =>
      typeof item.vocabulary === 'number' && item.vocabulary > 0
        ? [[item.name, item.vocabulary] as const]
        : [],
    ),
  )
  const nodes = { ...next.nodes }
  for (const wire of specWires(next, units)) {
    const shape = shapes.get(wire.source)
    const node = nodes[wire.target]
    if (!shape || !node || shape.length < 2) continue
    const fits: [string, number][] = [['in_features', shape.at(-1)!]]
    if (shape.length >= 3) fits.push(['in_channels', shape[1]!])
    const vocabulary = vocabularies.get(wire.source)
    if (vocabulary !== undefined) fits.push(['num_embeddings', vocabulary])
    for (const [param, size] of fits) {
      const current = nodes[wire.target]!
      if (!hasParam(units, current.unit, param) || current.params?.[param] === size) continue
      nodes[wire.target] = { ...current, params: { ...current.params, [param]: size } }
      notes.push(`${wire.target} の ${param} を ${size} にしました。`)
    }
    // 学習済みのモデル (tv.Model) は 3 チャンネルの画像だけを読み, チャンネルの引数を持たない
    if (shape.length === 4 && node.unit === TV_MODEL_UNIT && shape[1] !== 3) {
      notes.push(tvChannelsNote(wire.target, wire.source, shape[1]!))
    }
  }
  next = { ...next, nodes }
  if (info.base) {
    next = fillBase(next, info.base, nodeSources(next, info, units), units, opened, notes)
  }
  next = fillPretrained(next, info, units, notes)
  if (inferred) {
    next = fitBodyWidths(next, pretrainedBodies(next, info, units), inferred, units, notes)
  }
  for (const name of baseBodies(next, info.base, units)) {
    if (!bodyShapeKnown(inferred, name)) notes.push(unknownWidthNote(name))
  }

  // 需要の予測と発注の出力の値の数 (学ぶ分位点の水準の数. ML-EDA の outputs の 1 は水準
  // 1 つあたりなので使わない. 部品の無い定義は, 水準が分かれば下の全結合の head の値の数にする)
  if (info.demand && (Object.keys(next.outputs).length > 0 || !info.demand.levels?.length)) {
    const fitted = fitDemandOutputs(next, units, info.demand)
    return { spec: fitted.spec, notes: [...notes, ...fitted.notes] }
  }
  // 数値の配列の出力は, 正解の配列の形にそろえる (出す値の数では表せないので, 形を知らせるだけ)
  if (info.array) {
    notes.push(...arrayNotes(info.array))
    return { spec: next, notes }
  }
  // 出す値の数
  const outputs = info.outputs ?? null
  if (outputs === null) {
    notes.push(
      info.rank
        ? '出力 score はユーザーとアイテムの全ての組の点数の表なので、出力の大きさは変えていません。'
        : info.group
          ? GROUP_OUTPUT_NOTE
          : 'タスクを決めていないデータセットなので、出力の大きさは変えていません。',
    )
    return { spec: next, notes }
  }
  const first = info.inputs[0]!
  const outputNames = Object.keys(next.outputs)
  if (Object.keys(next.nodes).length === 0 && outputNames.length === 0) {
    // 文の入力 (単語の番号) は全結合では読めず学習で止まるので, head を置かずにテンプレートへ案内する.
    // 作り方が学習済みの重みを元に学ぶなら, 一から学習のテンプレートは合わないので, 文を学習済みのモデルの
    // tokenizer で書き出し直す案内にする
    if (typeof first.vocabulary === 'number') {
      if (info.based) {
        notes.push(textBasedNote(info.based.label, info.based.text_example ?? null))
        return { spec: next, notes, backTo: 'data' }
      }
      notes.push(TEXT_HEAD_NOTE)
      return { spec: next, notes }
    }
    // 学習済みのモデルの tokenizer で番号にした文も全結合では読めないので, head を置かない
    if (first.tokenizer) {
      notes.push(
        pretrainedTextNote(
          first.tokenizer.model,
          Boolean(info.based),
          info.based?.text_example ?? null,
        ),
      )
      return info.based ? { spec: next, notes } : { spec: next, notes, backTo: 'problem' }
    }
    // 部品の無い定義は, 2 次元の入力に全結合の head を置いて出力 out につなぐ
    if (first.shape.length === 2 && units.get(HEAD_UNIT)?.available && !('head' in next.inputs)) {
      const at = next.inputs[first.name]?.ui
      const x = (at?.x ?? 40) + 280
      const y = at?.y ?? 160
      next = {
        ...next,
        nodes: {
          head: {
            unit: HEAD_UNIT,
            params: { in_features: first.shape[1]!, out_features: outputs },
            inputs: first.name,
            ui: { x, y },
          },
        },
        outputs: { out: 'head' },
        ui: { ...next.ui, outputs: { ...next.ui?.outputs, out: { x: x + 280, y } } },
      }
      notes.push(`全結合の head (出力の値 ${outputs} 個) を置き、出力 out につなぎました。`)
      // 置くのは全結合 1 層だけなので, 次にすることを添える (head を置いたときだけ)
      notes.push(
        `このまま保存して学習できます。層を足すときは、「調整する」を開いて左の一覧から部品を置き、${first.name} と head の間につなぎます。`,
      )
      return { spec: next, notes }
    }
    notes.push(`出力の大きさ ${outputs} は最後の部品の引数に入れてください。`)
    return { spec: next, notes }
  }
  // 価格の最適化の売れた数の予測の値の数 (常に 1 つなので変えない)
  if (info.price) {
    notes.push(
      '出力の値の数は変えていません (販売数の予測は 1 行に 1 つの値なので、テンプレートの 1 のまま使います)。',
    )
    return { spec: next, notes }
  }
  // 効果の見積もりの 2 つ以上の出力のつなぎ元の out_features (出す値の数)
  if (info.uplift && outputNames.length > 1) {
    const nodes = { ...next.nodes }
    for (const output of outputNames) {
      const from = parseRef(next.outputs[output]!).name
      const node = nodes[from]
      if (!node || !hasParam(units, node.unit, 'out_features')) {
        notes.push(`出力 ${output} の大きさ ${outputs} は最後の部品の引数に手で入れてください。`)
        continue
      }
      if (node.params?.out_features !== outputs) {
        nodes[from] = { ...node, params: { ...node.params, out_features: outputs } }
      }
      notes.push(`${from} の out_features を ${outputs} にしました。`)
    }
    return { spec: { ...next, nodes }, notes }
  }
  const source = outputNames.length === 1 ? parseRef(next.outputs[outputNames[0]!]!).name : null
  const last = source ? next.nodes[source] : undefined
  // 最後の部品の出す数の引数 (全結合は out_features, 畳み込みは out_channels).
  // 点群の outputs は値の数でなく点の数なので, 形を変える部品 (Reshape) だけで合わせる
  const cloud = info.target_kind === 'point_cloud'
  const param = cloud
    ? undefined
    : ['out_features', 'out_channels'].find(
        (name) => source && last && hasParam(units, last.unit, name),
      )
  const reshaped = source && !param ? fitReshape(next, units, source, outputs) : null
  if (source && last && param) {
    if (last.params?.[param] !== outputs) {
      next = {
        ...next,
        nodes: {
          ...next.nodes,
          [source]: { ...last, params: { ...last.params, [param]: outputs } },
        },
      }
    }
    notes.push(`${source} の ${param} を ${outputs} にしました。`)
  } else if (reshaped) {
    next = reshaped.spec
    notes.push(reshaped.note)
  } else if (
    info.target_kind === 'text' &&
    source &&
    last &&
    hasParam(units, last.unit, 'model_name')
  ) {
    // 学習済みのモデルの頭をそのまま使う定義は, 語彙の数をモデルが決める (引数では変えない)
    notes.push(
      `出力 ${outputNames[0]!} の語彙の数は、学習済みのモデルを読む ${source} が決めます。` +
        `正解の文の語彙の数 ${outputs} と同じかは、問題を選んで保存するときに確かめます。`,
    )
  } else {
    notes.push(
      cloud
        ? `正解の点の数 ${outputs} には、最後に形を (点の数, 3) にする部品 (op.Reshape) を置いて手で合わせてください。`
        : `出力の大きさ ${outputs} は最後の部品の引数に手で入れてください。`,
    )
  }
  return { spec: next, notes }
}

/** 数値の配列の出力の形を伝える文 (テンプレートを使わない定義に出す. 形に合うテンプレートか, それが無い理由も添える) */
function arrayNotes(array: ArrayFit): string[] {
  const notes = [
    `正解の配列は 1 件が ${shapeText(array.target_shape)} (チャンネル数 ${array.target_shape[0]}) の形です。` +
      '出力の形は、件数の次元の後ろにこの形を続けたものにしてください。',
  ]
  if (array.note) notes.push(array.note)
  else if (array.example) notes.push(`この形に合うテンプレートは ${array.example} です。`)
  return notes
}

/** 通知に出す入力の形 (データセットで決まらない次元は ?. バッチの次元は例の大きさ) */
function summaryShape(item: DatasetInput): string {
  const dims = item.dataset_shape
  if (!dims || dims.length !== item.shape.length) return shapeText(item.shape)
  const sizes = item.shape.map((size, index) => (index > 0 && dims[index] === null ? '?' : size))
  return `[${sizes.join(', ')}]`
}

/** 表から日本語の名前を引く (表に無い値と Object の持つ名前は値のまま) */
function labelOf(labels: Readonly<Record<string, string>>, value: string): string {
  return Object.hasOwn(labels, value) ? labels[value]! : value
}

/**
 * 入れた結果の通知の頭 (入力の形, タスク, 目的の列か正解の項目, クラスの数, 出す値の数)
 *
 * @param tasks - タスクの名前の表 (バックエンドの `/api/names` が ML-Quest から返すもの. 読む前と表に無い値は英字のまま)
 * @param entries - 項目の種類の名前の表 (バックエンドの `/api/names` が ML-EDA から返すもの. 読む前と表に無い値は英字のまま)
 * @param kinds - データの種類の名前の表 (バックエンドの `/api/names` が ML-EDA から返すもの. 読む前と表に無い値は英字のまま)
 */
export function datasetSummary(
  info: DatasetInfo,
  tasks: Readonly<Record<string, string>> = {},
  entries: Readonly<Record<string, string>> = {},
  kinds: Readonly<Record<string, string>> = {},
): string {
  const inputs = info.inputs.map((item) => `${item.name} ${summaryShape(item)}`).join('、')
  const parts = [`入力 ${inputs}`]
  if (info.task) parts.push(`タスク ${labelOf(tasks, info.task)}`)
  if (info.target_kind)
    parts.push(`正解 ${info.target ?? ''} (${labelOf(entries, info.target_kind)})`)
  else if (info.target) parts.push(`目的変数 ${info.target}`)
  if (info.classes) parts.push(`クラス ${info.classes.length}`)
  if (info.array) parts.push(`正解の形 ${shapeText(info.array.target_shape)}`)
  else if (info.outputs != null)
    parts.push(
      info.target_kind === 'text' ? `語彙の数 ${info.outputs}` : `出力の値の数 ${info.outputs}`,
    )
  const from = info.rank
    ? labelOf(kinds, 'reactions')
    : info.group
      ? 'クラスタリングする表'
      : 'データセット'
  // 距離に基づく度合いは何も入れないので, 読んだことだけを出す
  const done = info.anomaly?.score === 'distance' ? 'を読みました' : 'から入れました'
  return `${from}${done}: ${parts.join('、')}。`
}
