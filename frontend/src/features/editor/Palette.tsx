import clsx from 'clsx'
import {
  ChevronDown,
  ChevronRight,
  Layers,
  Plus,
  RefreshCw,
  Scale,
  Search,
  Trash2,
} from 'lucide-react'
import { useDeferredValue, useId, useMemo, useState } from 'react'

import type { UnitSpec } from '../../lib/graph'
import { firstMatch, matchesQuery } from '../../lib/search'
import { UNIT_DRAG_TYPE } from '../../lib/flow'
import { groupLabel, groupUnits, isModuleGroup } from '../../lib/groups'
import { previewParams } from '../../lib/license'
import { WeightsPreview } from './WeightsPreview'

/** 部品を出どころと分類ごとに並べ, 検索して選べる一覧 */
export function Palette({
  units,
  onAdd,
  onAddWith,
  onImport,
  onRemove,
  notice,
  refreshable,
  onRefresh,
}: {
  units: UnitSpec[]
  /** 部分モデルの操作の結果の通知 (変わるたびに検索を消して見せる) */
  notice?: { text: string; title?: string } | null
  /** 部品を置く (focus はキーボードで置いた場合) */
  onAdd: (unit: UnitSpec, focus?: boolean) => void
  /** 引数の値を書いて部品を置く (学習済みの重みを選んでから置く場合) */
  onAddWith?: (unit: UnitSpec, params: Record<string, unknown>) => void
  /** 保存した定義を部分モデルとして写すダイアログを開く */
  onImport?: () => void
  /** 部分モデルを定義から消す */
  onRemove?: (unit: UnitSpec) => void
  /** コピーした元の定義からコピーし直せる部分モデルの部品の名前 */
  refreshable?: Set<string>
  /** 部分モデルをコピーした元の定義の今の中身でコピーし直す */
  onRefresh?: (unit: UnitSpec) => void
}) {
  const searchId = useId()
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState<Record<string, boolean>>({
    subgraph: true,
    ml_modelcontrol: true,
  })
  // 置く前に学習済みの重みを確認する欄を開いている部品の名前
  const [previewing, setPreviewing] = useState<string | null>(null)
  // 部分モデルを加えたら, 検索で隠れないように検索を消す (通知が変わった
  // 描画の中で前の通知と比べる)
  const [seen, setSeen] = useState(notice)
  if (notice !== seen) {
    setSeen(notice)
    if (notice) setQuery('')
  }

  // 名前と説明で絞り込み, 出どころごと (起動の設定のモジュールの自作の部品はモジュールごと) にまとめる
  // 打鍵の間は前の結果を見せ, 多くの部品の描き直しで入力を止めない
  const deferred = useDeferredValue(query)
  const groups = useMemo(() => {
    const text = deferred.trim().toLowerCase()
    return groupUnits(units.filter((unit) => matchesQuery(unit, text)))
  }, [units, deferred])

  return (
    <div className="flex h-full flex-col">
      <label htmlFor={searchId} className="sr-only">
        部品を探す
      </label>
      <div className="relative border-b border-line p-2">
        <Search className="absolute top-4 left-4 size-3.5 text-ink-3" aria-hidden />
        <input
          id={searchId}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          // Enter で, 絞り込んだ一番上の使える部品を置く (キーボードだけで置くため)
          // (日本語の変換の確定の Enter では置かない. Safari は keyCode 229)
          onKeyDown={(event) => {
            if (event.key !== 'Enter' || event.nativeEvent.isComposing) return
            if (event.keyCode === 229 || event.repeat) return
            const first = firstMatch(units, query)
            if (!first) return
            onAdd(first, true)
            // 置いた後は検索を消す (次に探すときに前の文字が残らないように)
            setQuery('')
          }}
          aria-describedby={`${searchId}-hint`}
          placeholder="部品を探す (例: conv、gcn)"
          className="h-8 w-full rounded-md border border-line bg-bg pr-2 pl-7 text-xs"
        />
        <p id={`${searchId}-hint`} className="sr-only">
          Enter で一番合う部品 (名前が一致するもの) を置きます。
        </p>
      </div>
      {onImport && (
        <div className="border-b border-line p-2">
          <button
            type="button"
            onClick={onImport}
            title="保存した定義か例を、この定義の中で 1 つの部品 (部分モデル) として使えるようにする"
            className="flex w-full items-center gap-1.5 rounded px-2 py-1 text-left text-xs text-ink-2 hover:bg-surface-2"
          >
            <Layers className="size-3.5 text-ink-3" aria-hidden />
            別の定義を部品にする
          </button>
          <p
            role="status"
            title={notice?.title}
            className="px-2 pt-1 text-[10px] text-ink-2 empty:hidden"
          >
            {notice?.text}
          </p>
        </div>
      )}
      <div className="min-h-0 flex-1 relative overflow-y-auto p-1">
        {groups.map(([source, items]) => {
          // 起動の設定に書いたモジュールのまとまりは, 閉じるまで開いておく
          const expanded = (open[source] ?? isModuleGroup(source)) || query.trim() !== ''
          // ライブラリが入っていないまとまりは, 理由と入れ方を見出しの下に 1 回だけ出す
          const reason = sharedReason(items)
          return (
            <section key={source} className="mb-1">
              <button
                type="button"
                onClick={() => setOpen((current) => ({ ...current, [source]: !expanded }))}
                aria-expanded={expanded}
                className="flex w-full items-center gap-1 rounded px-2 py-1 text-left text-xs font-semibold text-ink-2 hover:bg-surface-2"
              >
                {expanded ? (
                  <ChevronDown className="size-3.5" aria-hidden />
                ) : (
                  <ChevronRight className="size-3.5" aria-hidden />
                )}
                <span className="min-w-0 truncate" title={groupLabel(source)}>
                  {groupLabel(source)}
                </span>
                <span className="ml-auto shrink-0 font-normal text-ink-3">{items.length}</span>
              </button>
              {expanded && reason && (
                <p className="pr-2 pb-1 pl-6.5 text-[10px] break-words text-ink-2">{reason}</p>
              )}
              {expanded && (
                <ul>
                  {items.map((unit) => (
                    <li key={unit.name}>
                      <div className="flex items-start">
                        <button
                          type="button"
                          disabled={!unit.available}
                          onClick={() => onAdd(unit)}
                          // キャンバスにドラッグして, 落とした位置に置ける
                          draggable={unit.available}
                          onDragStart={(event) => {
                            event.dataTransfer.setData(UNIT_DRAG_TYPE, unit.name)
                            event.dataTransfer.effectAllowed = 'copy'
                          }}
                          title={unit.available ? unitTitle(unit) : appReason(unit.reason)}
                          className={clsx(
                            'group flex min-w-0 flex-1 items-start gap-1.5 rounded px-2 py-1 text-left',
                            unit.available ? 'hover:bg-surface-2' : 'cursor-not-allowed opacity-50',
                          )}
                        >
                          <Plus
                            className="mt-0.5 size-3 shrink-0 text-ink-3 group-hover:text-accent-text"
                            aria-hidden
                          />
                          <span className="min-w-0">
                            <span className="block truncate font-mono text-xs">{unit.name}</span>
                            {unit.available || reason ? (
                              <span className="block truncate text-[10px] text-ink-3">
                                {unit.description || unit.category}
                              </span>
                            ) : (
                              <span className="block text-[10px] break-words text-ink-3">
                                {appReason(unit.reason)}
                              </span>
                            )}
                          </span>
                        </button>
                        {onAddWith &&
                        unit.available &&
                        previewParams(unit).length > 0 &&
                        unit.weights_params?.length ? (
                          <button
                            type="button"
                            onClick={() =>
                              setPreviewing((current) => (current === unit.name ? null : unit.name))
                            }
                            aria-expanded={previewing === unit.name}
                            aria-label={`${unit.name} の学習済みの重みを確認する`}
                            title="置く前に、ライセンス、重みの大きさ、パラメータ数を確認する"
                            className={clsx(
                              'flex size-6 shrink-0 items-center justify-center rounded hover:bg-surface-2 hover:text-accent-text',
                              previewing === unit.name ? 'text-accent-text' : 'text-ink-3',
                            )}
                          >
                            <Scale className="size-3" aria-hidden />
                          </button>
                        ) : null}
                        {unit.source === 'subgraph' && onRefresh && refreshable?.has(unit.name) && (
                          <button
                            type="button"
                            onClick={() => onRefresh(unit)}
                            aria-label={`部分モデル ${unit.name} を元の定義からコピーし直す`}
                            title={`部分モデル ${unit.name} を、コピー元の定義の今の中身でコピーし直す`}
                            className="flex size-6 shrink-0 items-center justify-center rounded text-ink-3 hover:bg-surface-2 hover:text-accent-text"
                          >
                            <RefreshCw className="size-3" aria-hidden />
                          </button>
                        )}
                        {unit.source === 'subgraph' && onRemove && (
                          <button
                            type="button"
                            onClick={() => onRemove(unit)}
                            aria-label={`部分モデル ${unit.name} を消す`}
                            title={`部分モデル ${unit.name} を定義から消す`}
                            className="flex size-6 shrink-0 items-center justify-center rounded text-ink-3 hover:bg-surface-2 hover:text-critical-text"
                          >
                            <Trash2 className="size-3" aria-hidden />
                          </button>
                        )}
                      </div>
                      {onAddWith && previewing === unit.name && (
                        <WeightsPreview
                          unit={unit}
                          onPlace={(params) => {
                            onAddWith(unit, params)
                            setPreviewing(null)
                          }}
                        />
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </section>
          )
        })}
        {groups.length === 0 && (
          <p className="p-3 text-xs text-ink-3">見つかりません。別の言葉で探してください。</p>
        )}
      </div>
    </div>
  )
}

/** 使えない理由の入れ方を, このアプリの入れ方 (make setup EXTRAS=... に既定の project を添える) にする */
function appReason(reason: string): string {
  return reason.replace(/pip install -e "\.\[(\w+)\]"/g, 'make setup EXTRAS="project $1"')
}

/** まとまりの全ての部品が同じ理由で使えない場合の, その理由 (そうでなければ空) */
function sharedReason(units: UnitSpec[]): string {
  const [first] = units
  const shared = units.every((unit) => !unit.available && unit.reason === first?.reason)
  return first && shared ? appReason(first.reason) : ''
}

/** 部品の説明 (学習済みの重みを読める部品は, 置く前に横の天秤のボタンで確認できる案内を次の行に足す) */
function unitTitle(unit: UnitSpec): string {
  if (!unit.weights_params?.length) return unit.description
  return `${unit.description}\n学習済みの重みを読めます。横の天秤のボタンで、置く前にライセンス、重みの大きさ、パラメータ数を確認できます。`
}
