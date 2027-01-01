// 学習済みのモデルの出力の幅に, 後ろの部品の引数を合わせる

import { specWires, type Spec, type UnitSpec } from './graph'
import type { InferredShapes } from './subgraph'

/** 最初の全結合 (ここまでの幅だけが学習済みのモデルで決まる) */
const HEAD_UNIT = 'nn.Linear'

/** 入力の幅を引数に持つ部品 (引数の名前と, 幅を読む入力の次元) */
const WIDTH_PARAMS: Readonly<Record<string, { param: string; axis: number }>> = {
  'nn.BatchNorm1d': { param: 'num_features', axis: 1 },
  [HEAD_UNIT]: { param: 'in_features', axis: -1 },
}

/** 入力と同じ形を出す部品 (幅が合わずに形の推定が止まっても, 後ろへたどれる) */
const SAME_SHAPE_UNITS = new Set(['nn.BatchNorm1d', 'nn.Dropout'])

/** 形の推定の結果の 1 つの出力から, テンソルの形を読む (テンソルでなければ null) */
function tensorShape(value: unknown): number[] | null {
  const { kind, shape } = (value ?? {}) as { kind?: string; shape?: number[] }
  return kind === 'tensor' && Array.isArray(shape) ? shape : null
}

/** 学習済みのモデルの出力の特徴の幅 (4 次元の (バッチ, チャンネル, 高さ, 幅) は 2 番目, 他は最後の次元) */
function featureWidth(shape: readonly number[]): number | undefined {
  return shape.length === 4 ? shape[1] : shape.at(-1)
}

/** 形の推定の結果から, 学習済みのモデルのノードの出力の形が分かるか */
export function bodyShapeKnown(inferred: InferredShapes | null, name: string): boolean {
  return Object.values(inferred?.nodes[name]?.outputs ?? {}).some(
    (value) => tensorShape(value) !== null,
  )
}

/**
 * 学習済みのモデルの後ろの幅の引数 (nn.BatchNorm1d の num_features と, 最初の nn.Linear の
 * in_features) を, 形の推定で分かった学習済みのモデルの特徴の幅に合わせる. 前処理に合わせて
 * model_name を変えると特徴の幅も変わり, 後ろの部品の引数を手で直さないと学習できないため
 *
 * 引数を変えるのは, 部品に入る幅が学習済みのモデルの特徴の幅と同じときだけ. 違うのは, 途中の部品が
 * 特徴の次元を平均でつぶすなど, つなぎ方がモデルに合わないとき. 引数を合わせると, 特徴の
 * ほとんどを捨てた定義がエラーにならずに学習できてしまうので, 変えずに画面のエラーに任せる
 *
 * @param spec - 学習済みのモデルの名前をそろえた後の定義
 * @param bodies - 学習済みのモデルのノードの名前
 * @param inferred - spec の形の推定の結果
 * @param units - 部品の一覧
 * @param notes - 通知する文 (合わせた引数ごとに足す)
 */
export function fitBodyWidths(
  spec: Spec,
  bodies: readonly string[],
  inferred: InferredShapes,
  units: Map<string, UnitSpec>,
  notes: string[],
): Spec {
  const nodes = { ...spec.nodes }
  const wires = specWires(spec, units)
  // 形の推定が止まった部品のうち, 入力と同じ形を出すものの形
  const passed = new Map<string, number[]>()
  const visited = new Set(bodies)
  // feature は, たどり始めた学習済みのモデルの出力の特徴の幅 (学習済みのモデルのノードでは出力ごとに決める)
  const queue: { name: string; body: string; feature?: number }[] = bodies.map((name) => ({
    name,
    body: name,
  }))
  for (const { name, body, feature } of queue) {
    for (const wire of wires.filter((item) => item.source === name)) {
      const node = nodes[wire.target]
      const shape =
        tensorShape(inferred.nodes[name]?.outputs?.[wire.sourcePort]) ?? passed.get(name) ?? null
      if (!node || !shape || visited.has(wire.target)) continue
      visited.add(wire.target)
      const expected = feature ?? featureWidth(shape)
      const width = WIDTH_PARAMS[node.unit]
      const size = width ? shape.at(width.axis) : undefined
      if (width && size !== undefined && node.params?.[width.param] !== size) {
        // つなぎ方が合わない部品と, その後ろは変えない
        if (size !== expected) continue
        nodes[wire.target] = { ...node, params: { ...node.params, [width.param]: size } }
        notes.push(
          `${wire.target} の ${width.param} を、${body} の出力に合わせて ${size} にしました。`,
        )
      }
      if (node.unit === HEAD_UNIT) continue
      if (SAME_SHAPE_UNITS.has(node.unit)) passed.set(wire.target, shape)
      queue.push({ name: wire.target, body, feature: expected })
    }
  }
  return { ...spec, nodes }
}
