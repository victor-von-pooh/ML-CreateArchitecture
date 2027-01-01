// 問題の設定で選んだ公開のモデルと層 (ML-Quest の base) を, テンプレートの部品に入れる

import type { PretrainedSource } from './dataset'
import { hasParam, type NodeDef, type Spec, type UnitSpec } from './graph'
import { STAGE_NAMES } from './stage'

/** 選んだモデルと層 (API の BaseLayer) */
export interface BaseLayer {
  /** モデルの名前と層の言い方 */
  text: string
  /** ノードの名前から, 部品の引数の名前と入れる値への表 (どこに何を入れるかは ML-Quest が決める) */
  params: Record<string, Record<string, unknown>>
}

/** 選んだモデルと層と, 今の定義の違い */
export interface BaseNotice {
  /** 「入力と出力を作る」を押すと入るか (偽なら, 使う人が決めた値なので自動では変えない) */
  waiting: boolean
  /** 今, 勧めるテンプレートを開き直せば入れられるか (先にデータセットを書き出し直すか, もう開いているなら偽) */
  restart: boolean
  text: string
}

/** ノードの名前から, そのノードが読む入力にかけた前処理のモデルへの表 */
type NodeSources = ReadonlyMap<string, PretrainedSource>

/** モデルの名前と層の番号の引数 */
const MODEL_PARAM = 'model_name'
const LAYER_PARAM = 'layer'

/** 層の特徴を 1 件に 1 つにまとめた値の出力 (ML-ModelControl の hf.AudioFeatures など) */
const SUMMARY_PORT = 'summary'

/** ノードの引数の値 (書いていなければ null) */
function valueOf(node: NodeDef, param: string): unknown {
  return node.params?.[param] ?? null
}

/**
 * 選んだモデルと層を入れられる部品か (入れる値 (モデルの名前や層など) の引数を全て持ち, まとめた特徴を
 * 出す部品). 引数だけで見分けないのは, hf.AutoVisionModel なども層を選べるが, 層を測ったときと
 * 前処理が違うため
 */
function takesBase(
  units: Map<string, UnitSpec>,
  unit: string,
  values: Record<string, unknown>,
): boolean {
  return (
    Object.keys(values).every((param) => hasParam(units, unit, param)) &&
    (units.get(unit)?.outputs ?? []).some((port) => port.name === SUMMARY_PORT)
  )
}

/**
 * テンプレートのノードに入れる値 (入れるものが無ければ空の表)
 *
 * 入れるのは, 開いたテンプレートの値のままのノードだけ. 使う人が変えた値や, 前に保存した定義の値を, 記録
 * した値に戻さないため. 選んだモデルと層を入れられない部品 (takesBase) と, 別のモデルの前処理を
 * かけた入力を読むノードには, モデルの名前も入れない (選んだ層でない特徴を使う定義になるか,
 * 前処理と重みが合わなくなるため)
 *
 * @param opened - 開いたテンプレートの定義 (テンプレートから始めていなければ null)
 */
function plannedValues(
  spec: Spec,
  base: BaseLayer,
  sources: NodeSources,
  units: Map<string, UnitSpec>,
  opened: Spec | null,
): Map<string, Record<string, unknown>> {
  const plan = new Map<string, Record<string, unknown>>()
  for (const [name, values] of Object.entries(base.params)) {
    const node = spec.nodes[name]
    const first = opened?.nodes[name]
    if (!node || !first || !takesBase(units, node.unit, values)) continue
    if (
      ![...Object.keys(values), LAYER_PARAM].every(
        (param) => valueOf(node, param) === valueOf(first, param),
      )
    )
      continue
    const source = sources.get(name)
    if (source && source.model !== values[MODEL_PARAM]) continue
    const entries = Object.entries(values).filter(
      ([param, value]) =>
        valueOf(node, param) !== value &&
        // 前処理のある入力を読むノードのリビジョンは, 前処理にそろえる (fillPretrained)
        !(source && param === 'revision'),
    )
    if (entries.length > 0) plan.set(name, Object.fromEntries(entries))
  }
  return plan
}

/**
 * 選んだモデルと層を, 開いたテンプレートのままのノードに入れる
 *
 * @param notes - 知らせる文 (入れた引数ごとに足す)
 */
export function fillBase(
  spec: Spec,
  base: BaseLayer,
  sources: NodeSources,
  units: Map<string, UnitSpec>,
  opened: Spec | null,
  notes: string[],
): Spec {
  const nodes = { ...spec.nodes }
  for (const [name, values] of plannedValues(spec, base, sources, units, opened)) {
    const node = nodes[name]!
    nodes[name] = { ...node, params: { ...node.params, ...values } }
    for (const [param, value] of Object.entries(values)) {
      notes.push(
        `${name} の ${param} を、問題の設定で選んだモデルと層に合わせて ${String(value)} にしました。`,
      )
    }
  }
  return { ...spec, nodes }
}

/** 選んだモデルと層を入れる名前のノードのうち, 入れられる部品のもの (後ろの幅を合わせる元) */
export function baseBodies(
  spec: Spec,
  base: BaseLayer | null | undefined,
  units: Map<string, UnitSpec>,
): string[] {
  return Object.entries(base?.params ?? {}).flatMap(([name, values]) => {
    const node = spec.nodes[name]
    return node && takesBase(units, node.unit, values) ? [name] : []
  })
}

/** ノードが, 引数の値で学習済みの重みを読むか (ML-ModelControl の loads_weights と同じ) */
function loadsWeights(units: Map<string, UnitSpec>, node: NodeDef): boolean {
  const unit = units.get(node.unit)
  const defaults = Object.fromEntries((unit?.params ?? []).map((item) => [item.name, item.default]))
  const values: Record<string, unknown> = { ...defaults, ...node.params }
  return (unit?.weights_params ?? []).some((param) => Boolean(values[param]))
}

/** 学習済みの重みを読むノード (部分モデルの中のものは「部分モデル.ノード」の名前) */
function weightNodes(spec: Spec, units: Map<string, UnitSpec>): { name: string; node: NodeDef }[] {
  const graphs = [
    { prefix: '', nodes: spec.nodes },
    ...Object.entries(spec.subgraphs ?? {}).map(([name, graph]) => ({
      prefix: `${name}.`,
      nodes: graph.nodes,
    })),
  ]
  return graphs.flatMap(({ prefix, nodes }) =>
    Object.entries(nodes)
      .filter(([, node]) => loadsWeights(units, node))
      .map(([name, node]) => ({ name: `${prefix}${name}`, node })),
  )
}

/** ノードが読むモデルと層の言い方 */
function readText(name: string, node: NodeDef): string {
  const model = valueOf(node, MODEL_PARAM)
  if (typeof model !== 'string') return `${name} が別の重み (${node.unit}) を`
  const layer = valueOf(node, LAYER_PARAM)
  return `${name} が ${model} の${layer === null ? '最後の層を' : `層 ${String(layer)} を`}`
}

/**
 * 選んだモデルと層が今の定義に入っていないときの通知 (入っているか, 部品を 1 つも置いていなければ
 * null). わざと変えたのかもしれないので, 知らせるだけで止めない
 *
 * @param opened - 開いたテンプレートの定義 (テンプレートから始めていなければ null)
 */
export function baseNotice(
  spec: Spec,
  base: BaseLayer,
  sources: NodeSources,
  units: Map<string, UnitSpec>,
  opened: Spec | null,
): BaseNotice | null {
  if (plannedValues(spec, base, sources, units, opened).size > 0) {
    return {
      waiting: true,
      restart: false,
      text:
        `問題の設定で選んだモデルと層は、${base.text} です。まだ定義に入っていません。` +
        '「データセットと学習のプロジェクト」の「入力と出力を作る」を押すと入ります。',
    }
  }
  const chosen = Object.values(base.params)
  const found = weightNodes(spec, units)
  const same = found.some(({ node }) =>
    chosen.some(
      (values) =>
        valueOf(node, MODEL_PARAM) === values[MODEL_PARAM] &&
        valueOf(node, LAYER_PARAM) === (values[LAYER_PARAM] ?? null),
    ),
  )
  if (same || Object.keys(spec.nodes).length === 0) return null
  const other = found
    .map(({ name }) => sources.get(name))
    .find((source) => source && !chosen.some((values) => values[MODEL_PARAM] === source.model))
  const fits = found.some(({ node }) =>
    chosen.some((values) => takesBase(units, node.unit, values)),
  )
  const now =
    found.length === 0
      ? '今の定義には、学習済みの重みを読む部品がありません。'
      : `今の定義では、${found.map(({ name, node }) => readText(name, node)).join('、')}使います。`
  const remedy = other
    ? `データセットは ${other.model} の前処理で書き出してあるので、選んだモデルを使うなら、${STAGE_NAMES.data}の段階で書き出し直してから、勧めるテンプレートを開き直してください。`
    : fits
      ? '選んだモデルと層を使うなら、「調整する」で部品の model_name と layer を直すか、勧めるテンプレートを開き直してください。'
      : '選んだモデルと層を使うなら、勧めるテンプレートを開き直してください。'
  return {
    waiting: false,
    restart: !other,
    text:
      `問題の設定で選んだモデルと層は、${base.text} ですが、今の定義とは違います。` +
      `${now}${remedy}わざと変えたのなら、このままで構いません。`,
  }
}
