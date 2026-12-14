// 確認のエラーと注意の, 画面に出す形

import type { Issue } from '../api/client'

/**
 * エラーの場所を画面向けにする (引数と入力元は名前だけにし, 定義全体の項目の
 * 場所は文に含まれるので出さない)
 */
export function friendlyLocation(issue: Issue): string | null {
  const location = issue.location ?? ''
  if (!location || ['nodes', 'outputs', 'inputs'].includes(location)) return null
  return location.replace(/^(params|forward_params|inputs)\./, '')
}

/** 画面の操作で直すエラーは, 画面の言葉の文にする (定義の項目の名前を出さない) */
export function friendlyMessage(issue: Issue): string {
  if (issue.code === 'no_nodes') return '部品を 1 つ以上置いてください。'
  if (issue.code === 'no_outputs') return '出力を 1 つ以上足してください (「調整する」の「出力」)。'
  if (issue.code === 'no_inputs') return '入力を 1 つ以上足してください (「調整する」の「入力」)。'
  return issue.message
}

// 何も作っていない定義で, エラーや注意として出さない確認の結果 (部品が無い, 出力が無い,
// 入力を使っていない). まだ始めていないだけなので, 代わりに始め方を案内する
const UNSTARTED_CODES = new Set(['no_nodes', 'no_outputs', 'unused_input'])

/** 何も作っていない定義 (部品, 出力, 部分モデルが無い) か */
export function isUnstarted(spec: {
  nodes: Record<string, unknown>
  outputs: Record<string, unknown>
  subgraphs?: Record<string, unknown> | null
}): boolean {
  return (
    Object.keys(spec.nodes).length === 0 &&
    Object.keys(spec.outputs).length === 0 &&
    Object.keys(spec.subgraphs ?? {}).length === 0
  )
}

/** 定義全体のエラーと注意のうち, 画面に出すもの (何も作っていない定義では, 始める前の結果を除く) */
export function shownIssues(spec: Parameters<typeof isUnstarted>[0], issues: Issue[]): Issue[] {
  return isUnstarted(spec) ? withoutUnstarted(issues) : issues
}

/** 何も作っていない定義の確認の結果 (部品が無い, 出力が無い, 入力を使っていない) を除く */
export function withoutUnstarted(issues: Issue[]): Issue[] {
  return issues.filter((issue) => !UNSTARTED_CODES.has(issue.code))
}
