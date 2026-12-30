// 確認のエラーと注意の, 画面に出す形

import type { Issue } from '../api/client'
import { connectedNames, type Spec } from './graph'
import { subgraphUsers } from './subgraph'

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

/** 予測に使われない入力 (「決めること」と, 保存するダイアログで知らせるもの) */
export interface UnusedInput {
  name: string
  /** 入力のある部分モデル (本体なら null) */
  sub: string | null
  /** どこかの部品につないであるか (つないだ先が出力に届かない. 偽なら, どこにもつないでいない) */
  connected: boolean
  message: string
}

/** 入力をどこかの部品か出力につないであるか (sub は入力のある部分モデル. その入力が無ければ null) */
function isConnected(whole: Spec, name: string, sub: string | null): boolean | null {
  const graph = sub === null ? whole : whole.subgraphs?.[sub]
  return graph && name in graph.inputs ? connectedNames(graph).has(name) : null
}

/** 使っていない入力の確認の結果が指す, 部分モデルと入力の名前 (editing は確かめた部分モデル) */
function unusedPlace(issue: Issue, editing: string | null) {
  const name = /(?:^|\.)inputs\.([^.]+)$/.exec(issue.location ?? '')?.[1]
  if (issue.code !== 'unused_input' || name === undefined) return null
  return { name, sub: issue.subgraph ?? editing }
}

/**
 * 本体 (確かめた定義) の確認の結果から, 知らせる使っていない入力を選ぶ. 出力の無い定義では, 全ての
 * 入力が使っていない扱いになるので選ばない (何も作っていないか, 出力が無いことをエラーで出しているため).
 * 使っていない部分モデルの中の入力も除く
 */
export function unusedInputs(whole: Spec, issues: Issue[]): UnusedInput[] {
  if (Object.keys(whole.outputs).length === 0) return []
  return issues.flatMap((issue) => {
    const place = unusedPlace(issue, null)
    if (place === null) return []
    const { name, sub } = place
    const connected = isConnected(whole, name, sub)
    if (connected === null) return []
    if (sub !== null) {
      const users = subgraphUsers(whole, sub)
      if (users.nodes.length + users.subgraphs.length === 0) return []
    }
    return [{ name, sub, connected, message: issue.message }]
  })
}

/**
 * 前の確認の結果のうち, 今の定義でも言えるものだけを残す. 確認の後に消した入力, つないだ入力,
 * つなぎを外した入力は, 次の確認を待たずに除く (別の定義を開いた直後に, 前の定義の注意が出ないように)
 */
export function stillUnused(whole: Spec, unused: UnusedInput[]): UnusedInput[] {
  if (Object.keys(whole.outputs).length === 0) return []
  return unused.filter(({ name, sub, connected }) => isConnected(whole, name, sub) === connected)
}

/**
 * 画面で編集している定義 (editing はその部分モデル. 本体なら null) の確認の結果から, 知らせてある
 * 使っていない入力を除く (同じ注意を 2 か所に出さないため)
 */
export function withoutUnused(
  issues: Issue[],
  unused: UnusedInput[],
  editing: string | null,
): Issue[] {
  return issues.filter((issue) => {
    const place = unusedPlace(issue, editing)
    return !unused.some((item) => item.name === place?.name && item.sub === place.sub)
  })
}
