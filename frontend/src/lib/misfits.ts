import type { CheckResult } from '../api/client'
import { failedNodes } from './format'
import type { Spec } from './graph'
import { friendlyMessage } from './issues'

/** モデルの中で合わない所 (id は直す部品か出力, label はその名前. 部品の決まらない所は null と空) */
export type Misfit = { id: string | null; label: string; text: string }

/**
 * 形の推定のエラーの文から, 画面に出す文を作る. 直し方 (「 → 」の後ろ) があればそれを, 無ければ入る値の
 * 形を出す. どちらも読めない文はそのまま (エラーの全文は, 部品を選んだときの詳細の欄に出る)
 */
function remedy(error: string): string {
  const at = error.indexOf(' → ')
  if (at !== -1) return error.slice(at + 3)
  const given = /\(入力された値: (.+)\)/.exec(error)
  return given ? `この部品の計算が失敗します。入る値は ${given[1]} です。` : error
}

/** 確認の結果から, 学習が失敗する所 (確認のエラーと, 形の推定で失敗した部品と出力) を並べる */
export function misfitsOf(check: CheckResult, spec: Spec): Misfit[] {
  const errors = check.issues
    .filter((issue) => issue.severity === 'error')
    .map((issue) => {
      const node = issue.node && issue.node in spec.nodes ? issue.node : null
      return { id: node, label: node ?? '', text: friendlyMessage(issue) }
    })
  const failed = failedNodes(check, spec).map(({ id, label, error }) => ({
    id,
    label,
    text: remedy(error),
  }))
  return [...errors, ...failed]
}
