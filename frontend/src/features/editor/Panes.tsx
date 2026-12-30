import clsx from 'clsx'
import { AlertTriangle, Info } from 'lucide-react'
import type { ReactNode } from 'react'

import type { CheckResult, Issue } from '../../api/client'
import { failedNodes, formatCount } from '../../lib/format'
import { SUBGRAPH_PREFIX, type Spec } from '../../lib/graph'
import { friendlyMessage, isUnstarted, shownIssues } from '../../lib/issues'
import type { NodeLicense } from '../../lib/useLicenses'
import { CustomModuleHint } from './CustomModuleHint'
import { IssueList } from './fields'
import { LicenseCard } from './PretrainedLicense'

/** ノードの名前 (部分モデルの中のノードは部分モデルの名前を添える) */
function nodeLabel(license: { node: string; sub: string | null }): string {
  return license.sub ? `${SUBGRAPH_PREFIX}${license.sub} の ${license.node}` : license.node
}

/** 選ぶボタンを持つ一覧の 1 行 */
function PickRow({
  label,
  onPick,
  children,
  error,
}: {
  label: string
  onPick: () => void
  children: ReactNode
  error?: boolean
}) {
  return (
    <li>
      <button
        type="button"
        onClick={onPick}
        className="w-full rounded-md px-2 py-1 text-left text-[13px] hover:bg-surface-2"
      >
        <span className="font-mono font-semibold">{label}</span>
        <span
          className={clsx(
            'block [overflow-wrap:anywhere]',
            error ? 'text-critical-text' : 'text-warning-text',
          )}
        >
          {children}
        </span>
      </button>
    </li>
  )
}

/**
 * ① 決める欄の, 直さないと先へ進めないもの (エラーのあるノード, 定義全体のエラー) と,
 * 確認が要る学習済みの重みのライセンス (商用で使えない, 商用で使えるか分からない)
 */
export function DecideIssues({
  spec,
  check,
  licenses,
  onPick,
}: {
  /** 画面で編集している定義 (部分モデルを編集している間はその部分モデル) */
  spec: Spec
  check: CheckResult | undefined
  licenses: NodeLicense[]
  /** ノードか出力を選んで「調整する」の欄で開く (sub が null なら本体, 省けば今編集している定義) */
  onPick: (id: string, sub?: string | null) => void
}) {
  const issues = check?.issues ?? []
  const errors = issues.filter((issue) => issue.severity === 'error')
  const global = shownIssues(
    spec,
    errors.filter((issue) => !issue.node),
  )
  const nodes = Object.entries(
    errors.reduce<Record<string, string[]>>((found, issue) => {
      if (issue.node && issue.node in spec.nodes) {
        ;(found[issue.node] ??= []).push(friendlyMessage(issue))
      }
      return found
    }, {}),
  )
  const failed = failedNodes(check, spec)
  const alerts = licenses.filter((license) => license.info?.alert)
  if (global.length + nodes.length + failed.length + alerts.length === 0) return null
  return (
    <div className="space-y-3">
      {(global.length > 0 || nodes.length > 0 || failed.length > 0) && (
        <section aria-label="直すところ" className="space-y-1">
          <h3 className="text-sm font-semibold text-critical-text">
            直すところ ({global.length + nodes.length + failed.length})
          </h3>
          <IssueList issues={global} />
          <ul className="space-y-0.5">
            {nodes.map(([node, messages]) => (
              <PickRow key={node} label={node} onPick={() => onPick(node)} error>
                {messages.join(' ')}
              </PickRow>
            ))}
            {failed.map(({ id, label, error }) => (
              <PickRow key={id} label={label} onPick={() => onPick(id)} error>
                {error}
              </PickRow>
            ))}
          </ul>
        </section>
      )}
      {alerts.length > 0 && (
        <section aria-label="確認が要るライセンス" className="space-y-1">
          <h3 className="text-sm font-semibold text-warning-text">
            確認が要る学習済みの重みのライセンス ({alerts.length})
          </h3>
          <p className="text-xs text-ink-2">
            使ってよいかを確かめてから学習してください。ノードを押すと、詳しい条件を開きます。
          </p>
          <ul className="space-y-0.5">
            {alerts.map((license) => (
              <PickRow
                key={`${license.sub ?? ''}:${license.node}`}
                label={nodeLabel(license)}
                onPick={() => onPick(license.node, license.sub)}
                error={license.info?.status === 'noncommercial'}
              >
                {license.info?.message}
              </PickRow>
            ))}
          </ul>
        </section>
      )}
    </div>
  )
}

/** ③ 詳しく見る欄 (形の推定の結果と注意, 自作の部品の手引き, 確認の要らないライセンス, YAML と Python のコード) */
export function DetailPane({
  spec,
  check,
  noticed = false,
  licenses,
  codeActions,
}: {
  spec: Spec
  /** 確認の結果 (① に出した使っていない入力の注意は除いてある) */
  check: CheckResult | undefined
  /** ① に出した注意があるか (あれば「注意はありません」と書かない) */
  noticed?: boolean
  licenses: NodeLicense[]
  /** YAML と Python のコードを見るボタン */
  codeActions: ReactNode
}) {
  const issues: Issue[] = check?.issues ?? []
  const warnings = shownIssues(
    spec,
    issues.filter((issue) => issue.severity !== 'error'),
  )
  const plain = licenses.filter((license) => license.info && !license.info.alert)
  return (
    <div className="space-y-5 text-[13px]">
      <section aria-labelledby="detail-shapes" className="space-y-2">
        <h3 id="detail-shapes" className="text-[17px] font-semibold">
          形の推定の結果
        </h3>
        <dl className="grid max-w-md grid-cols-2 gap-1">
          <dt className="text-ink-3">パラメータ数</dt>
          <dd className="font-mono">{formatCount(check?.params)}</dd>
          <dt className="text-ink-3">学習するパラメータ数</dt>
          <dd className="font-mono">{formatCount(check?.trainable)}</dd>
        </dl>
        {check?.estimated_only && (
          <p className="text-warning-text">
            パラメータ数が上限を超えるので、形は推定していません。
          </p>
        )}
        {warnings.length > 0 ? (
          <>
            <h4 className="text-sm font-semibold text-ink-2">注意 ({warnings.length})</h4>
            <ul className="space-y-1">
              {warnings.map((issue, index) => (
                <li key={`${issue.code}-${index}`} className="flex gap-1.5 text-warning-text">
                  <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
                  <span>
                    {issue.node && <span className="font-mono">{issue.node}: </span>}
                    {friendlyMessage(issue)}
                  </span>
                </li>
              ))}
            </ul>
          </>
        ) : (
          !isUnstarted(spec) && !noticed && <p className="text-ink-3">注意はありません。</p>
        )}
        <CustomModuleHint issues={issues} />
      </section>
      {plain.length > 0 && (
        <section aria-labelledby="detail-licenses" className="space-y-2">
          <h3 id="detail-licenses" className="text-[17px] font-semibold">
            学習済みの重みのライセンス
          </h3>
          <ul className="grid gap-2 md:grid-cols-2">
            {plain.map((license) => (
              <li key={`${license.sub ?? ''}:${license.node}`} className="space-y-1 text-xs">
                <p className="font-mono font-semibold">{nodeLabel(license)}</p>
                <LicenseCard info={license.info!} />
              </li>
            ))}
          </ul>
        </section>
      )}
      <section aria-labelledby="detail-code" className="space-y-2">
        <h3 id="detail-code" className="text-[17px] font-semibold">
          定義の中身
        </h3>
        <p className="text-ink-2">
          保存する形の YAML と、同じモデルを作る Python のコードを見て、コピーできます。
        </p>
        <div className="flex flex-wrap gap-2">{codeActions}</div>
      </section>
    </div>
  )
}

/** ① の頭の, 残っている決めることの 1 文の印 (エラーなら赤の三角, 他は案内の印) */
export function RemainingMark({ error }: { error: boolean }) {
  return error ? (
    <AlertTriangle className="mt-0.5 size-4 shrink-0 text-critical-text" aria-hidden />
  ) : (
    <Info className="mt-0.5 size-4 shrink-0 text-accent" aria-hidden />
  )
}
