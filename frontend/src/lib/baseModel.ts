// 問題の設定で選んだ公開のモデルと層 (ML-Quest の base) を, 雛形の部品に入れる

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
  text: string
}

/** ノードの名前から, そのノードが読む入力にかけた前処理のモデルへの表 */
type NodeSources = ReadonlyMap<string, PretrainedSource>

/** モデルの名前と層の番号の引数 */
const MODEL_PARAM = 'model_name'
const LAYER_PARAM = 'layer'

/** ノードの引数の値 (書いていなければ null) */
function valueOf(node: NodeDef, param: string): unknown {
  return node.params?.[param] ?? null
}

/**
 * 雛形のノードに入れる値 (入れるものが無ければ空の表)
 *
 * 入れるのは, 開いた雛形の値のままのノードだけ. 使う人が変えた値や, 保存した定義の値を, 記録した
 * 値に戻さないため. 層を選べない部品と, 別のモデルの前処理をかけた入力を読むノードには, モデルの
 * 名前も入れない (選んだ層でない特徴を使う定義になるか, 前処理と重みが合わなくなるため)
 *
 * @param opened - 開いてから保存していない雛形の定義 (雛形から始めていなければ null)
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
    if (!node || !first || node.unit !== first.unit) continue
    if (
      ![...Object.keys(values), LAYER_PARAM].every(
        (param) => valueOf(node, param) === valueOf(first, param),
      )
    )
      continue
    if (LAYER_PARAM in values && !hasParam(units, node.unit, LAYER_PARAM)) continue
    const source = sources.get(name)
    if (source && source.model !== values[MODEL_PARAM]) continue
    const entries = Object.entries(values).filter(
      ([param, value]) =>
        hasParam(units, node.unit, param) &&
        valueOf(node, param) !== value &&
        // 前処理のある入力を読むノードのリビジョンは, 前処理にそろえる (fillPretrained)
        !(source && param === 'revision'),
    )
    if (entries.length > 0) plan.set(name, Object.fromEntries(entries))
  }
  return plan
}

/**
 * 選んだモデルと層を, 開いた雛形のままのノードに入れる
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

/** 選んだモデルと層を入れる名前のノードのうち, 既製のモデルを読むもの (後ろの幅を合わせる元) */
export function baseBodies(
  spec: Spec,
  base: BaseLayer | null | undefined,
  units: Map<string, UnitSpec>,
): string[] {
  return Object.keys(base?.params ?? {}).filter((name) => {
    const node = spec.nodes[name]
    return node !== undefined && hasParam(units, node.unit, MODEL_PARAM)
  })
}

/** 学習済みの重みを読むノード (部分モデルの中も) */
function weightNodes(
  spec: Spec,
  units: Map<string, UnitSpec>,
): { name: string; node: NodeDef; inner: boolean }[] {
  const graphs = [
    { prefix: '', nodes: spec.nodes },
    ...Object.entries(spec.subgraphs ?? {}).map(([name, graph]) => ({
      prefix: `${name}.`,
      nodes: graph.nodes,
    })),
  ]
  return graphs.flatMap(({ prefix, nodes }) =>
    Object.entries(nodes)
      .filter(
        ([, node]) =>
          (hasParam(units, node.unit, MODEL_PARAM) ||
            (units.get(node.unit)?.weights_params?.length ?? 0) > 0) &&
          node.params?.pretrained !== false,
      )
      .map(([name, node]) => ({ name: `${prefix}${name}`, node, inner: prefix !== '' })),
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
 * 選んだモデルと層が今の定義に入っていないときの通知 (入っているか, 比べる部品が無ければ null).
 * わざと変えたのかもしれないので, 知らせるだけで止めない
 *
 * @param opened - 開いてから保存していない雛形の定義 (雛形から始めていなければ null)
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
  if (found.length === 0 || same) return null
  const other = found
    .map(({ name, inner }) => (inner ? undefined : sources.get(name)))
    .find((source) => source && !chosen.some((values) => values[MODEL_PARAM] === source.model))
  const remedy = other
    ? `データセットは ${other.model} の前処理で書き出してあるので、選んだモデルを使うなら、${STAGE_NAMES.data}の段階で書き出し直してください。`
    : '選んだモデルと層を使うなら、「調整する」で部品の model_name と layer を直してください。'
  return {
    waiting: false,
    text:
      `問題の設定で選んだモデルと層は、${base.text} ですが、今の定義とは違います。` +
      `今の定義では、${found.map(({ name, node }) => readText(name, node)).join('、')}使います。` +
      `${remedy}わざと変えたのなら、このままで構いません。`,
  }
}
