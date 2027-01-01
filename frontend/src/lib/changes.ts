// 「調整する」の欄のたたんだ行に出す, 始めた定義から変えた項目の数

import type { Spec } from './graph'

/** 位置 (ui) を除いた値 (並べ直しやドラッグは項目を変えたことにしないため) */
function withoutUi(value: unknown): unknown {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return value
  const { ui: _ui, ...rest } = value as Record<string, unknown>
  return rest
}

/** 2 つの辞書で, 足した, 消した, 中身を変えたキーの数 */
function changedKeys(
  before: Record<string, unknown> | undefined,
  after: Record<string, unknown> | undefined,
): number {
  const left = before ?? {}
  const right = after ?? {}
  const keys = new Set([...Object.keys(left), ...Object.keys(right)])
  let count = 0
  for (const key of keys) {
    if (!(key in left) || !(key in right)) count += 1
    else if (JSON.stringify(withoutUi(left[key])) !== JSON.stringify(withoutUi(right[key])))
      count += 1
  }
  return count
}

/**
 * 始めた定義 (開いた定義, テンプレート, データセットから作った定義など) から変えた項目の数.
 * 項目は, 入力, ノード, 出力, 部分モデルの 1 つずつ. 位置だけの変更は数えない
 */
export function changedItems(base: Spec, current: Spec): number {
  return (
    changedKeys(base.inputs, current.inputs) +
    changedKeys(base.nodes, current.nodes) +
    changedKeys(base.outputs, current.outputs) +
    changedKeys(base.subgraphs, current.subgraphs)
  )
}

/** 「調整する」のたたんだ行の要約 (「既定のまま」か「<数> 項目を変えた」) */
export function adjustSummary(base: Spec, current: Spec): string {
  const count = changedItems(base, current)
  return count === 0 ? '既定のまま' : `${count} 項目を変えた`
}
