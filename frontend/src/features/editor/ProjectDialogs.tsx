import { hashKey, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { ClipboardList, FlaskConical, History, LayoutTemplate } from 'lucide-react'
import { useCallback, useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react'

import {
  ApiError,
  contractDetail,
  useApi,
  type Api,
  type ContractKind,
  type ContractRefusal,
  type DatasetInputs,
  type ExperimentList,
  type ProblemEntry,
  type ProblemList,
  type ProjectTarget,
} from '../../api/client'
import { PlaceDetails } from '../../components/PlaceDetails'
import { Badge, Button, Dialog, ErrorBox, Spinner, type BadgeTone } from '../../components/ui'
import { notCarriedText, readCarried, type CarriedRead } from '../../lib/carried'
import type { BaseNotice } from '../../lib/baseModel'
import {
  datasetInputsKey,
  useBaseNotice,
  useDatasetMatch,
  useRepeatedSteps,
} from '../../lib/datasetMismatch'
import { useProgressChange } from '../../lib/progress'
import {
  applyDatasetInputs,
  pretrainedBodies,
  sameDefinition,
  templateValues,
  type ArgNames,
  type TemplateApplied,
} from '../../lib/dataset'
import { misfitsOf, type Misfit } from '../../lib/misfits'
import type { Spec, UnitSpec } from '../../lib/graph'
import type { UnusedInput } from '../../lib/issues'
import { withoutEnd } from '../../lib/format'
import { nextStepText, problemIdOf, STAGE_NAMES, useStage } from '../../lib/stage'
import { rememberedModelName, rememberModelName } from '../../lib/projectModelNames'
import type { InferredShapes } from '../../lib/subgraph'
import { templateAction, templateConfirm, templateReason } from '../../lib/template'
import { stateName, useStateNames } from '../../lib/useNames'
import { useShortPath } from '../../lib/useShortPath'
import { StepWarning } from './StepWarning'
import { UnusedInputs } from './UnusedInputs'

// 最後に確かめたプロジェクトとデータセットの場所を, ブラウザに保存する鍵
const PROJECT_KEY = 'ml-createarchitecture:project-path'
const DATASET_KEY = 'ml-createarchitecture:dataset-path'

/** 保存した場所を読む (読めない場合は空) */
function remembered(key: string): string {
  try {
    return window.localStorage.getItem(key) ?? ''
  } catch {
    return ''
  }
}

/** 場所を保存する (書けない場合は保存しない) */
function remember(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value)
  } catch {
    // 保存できなくても操作は続ける
  }
}

/**
 * データセットを入れる前の準備: 読んだときの定義 (入れる前に今の定義と照らすため), テンプレートのままの
 * 定義を書き換えた結果 (テンプレートでなければ null), テンプレートを照らせなかった通知と, 通知に出すテンプレートの引数の
 * 名前の表 (読んだときに読めた表. 定義に入れる通知も同じ表で作り, 名前の有無が混ざらないように),
 * 学習済みのモデルの出力の幅を知るための形の推定の結果 (要らないか, 推定できなければ null)
 */
export type DatasetTemplate = {
  base: Spec
  applied: TemplateApplied | null
  notes: string[]
  argNames: ArgNames
  inferred: InferredShapes | null
}

/**
 * データセットから読んだ結果を定義に入れた結果: 知らせる文, 定義に入れたか,
 * 問題の設定の段階へ戻って作り方を変える必要があるか
 */
export type DatasetApplied = {
  lines: string[]
  applied: boolean
  backTo?: 'problem' | 'data'
}

/**
 * 定義が書き換えられるテンプレートのままなら, データセットから決めた引数で ML-ModelControl の
 * adapt_example に書き換えさせる (テンプレートでないか, 距離に基づく度合いで定義が要らなければ applied は
 * null). 照らすか書き換えるのに失敗した場合も, テンプレートでない定義の決め方で入れられるよう applied を
 * null にして理由を知らせる (データセットを読んだ結果を捨てないため)
 */
async function adaptToDataset(
  api: Api,
  spec: Spec,
  info: DatasetInputs,
  argNames: ArgNames,
): Promise<Omit<DatasetTemplate, 'inferred'>> {
  if (info.anomaly?.score === 'distance') return { base: spec, applied: null, notes: [], argNames }
  try {
    const match = await api.matchTemplate(spec)
    if (!match) return { base: spec, applied: null, notes: [], argNames }
    const { values, notes } = templateValues(match, spec, info, argNames)
    const adapted = await api.adaptTemplate(spec, match.name, values)
    const applied = {
      name: adapted.name,
      spec: adapted.spec as unknown as Spec,
      args: adapted.args,
      notes,
    }
    return { base: spec, applied, notes: [], argNames }
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error)
    return {
      base: spec,
      applied: null,
      notes: [
        `テンプレートのままかを確認できなかったので、テンプレートでない定義の決め方で入れました (${withoutEnd(reason)})。`,
      ],
      argNames,
    }
  }
}

/**
 * 学習済みのモデルの名前と層を, 前処理と問題の設定で選んだものにそろえた定義の形を推定する (後ろの
 * 部品の幅を, 学習済みのモデルの出力に合わせるため). そろえる学習済みのモデルが無いか, 確認に失敗したら null
 */
async function inferBodies(
  api: Api,
  spec: Spec,
  info: DatasetInputs,
  units: Map<string, UnitSpec>,
  opened: Spec | null,
): Promise<InferredShapes | null> {
  const trial = applyDatasetInputs(spec, info, units, null, {}, null, opened).spec
  if (pretrainedBodies(trial, info, units).length === 0) return null
  return api.check(trial).catch(() => null)
}

/**
 * 場所を書く欄 (Enter で決める). 説明は hint なら欄の下に出し, hintId なら「詳しく」に畳んだ
 * 説明の要素を指す (どちらも欄の説明として読み上げる)
 */
function PathField({
  label,
  hint,
  hintId,
  value,
  onChange,
  placeholder,
}: {
  label: string
  hint?: string
  hintId?: string
  value: string
  onChange: (value: string) => void
  placeholder: string
}) {
  const id = useId()
  return (
    <div className="space-y-1">
      <label htmlFor={id} className="block text-[13px] font-semibold text-ink-2">
        {label}
      </label>
      <input
        id={id}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        aria-describedby={hint ? `${id}-hint` : hintId}
        placeholder={placeholder}
        spellCheck={false}
        className="h-8 w-full rounded-md border border-line bg-bg px-2 font-mono text-xs"
      />
      {hint && (
        <p id={`${id}-hint`} className="text-[11px] text-ink-3">
          {hint}
        </p>
      )}
    </div>
  )
}

/** 手順の状態 (済み, 次に押す, まだ, 選べる, 選べない, 前の問題から引き継いでいない, 要らない) */
type StepState = 'done' | 'next' | 'todo' | 'optional' | 'blocked' | 'none' | 'skip'

// 手順の状態のラベルの色と語 (状態の名前は名詞の形)
// 「次」は動いている状態でなく次の手順の目印なので, 状態の印を出さない (mark: false)
const STEP_LABELS: Record<StepState, { tone: BadgeTone; text: string; mark?: boolean }> = {
  done: { tone: 'done', text: '済み' },
  next: { tone: 'running', text: '次', mark: false },
  todo: { tone: 'todo', text: '未着手' },
  optional: { tone: 'todo', text: '任意' },
  blocked: { tone: 'warn', text: '選べません' },
  none: { tone: 'warn', text: '引き継ぎなし' },
  skip: { tone: 'todo', text: '不要' },
}

/**
 * 手順の見出し. 番号 (読み上げない), 見出し (h3. 欄の名前), 状態のラベルを横に並べる
 */
function StepHeading({
  id,
  number,
  title,
  state,
}: {
  id: string
  /** 手順の番号 (無ければ出さない) */
  number?: number
  title: ReactNode
  state: StepState
}) {
  const label = STEP_LABELS[state]
  return (
    <div className="flex flex-wrap items-center gap-2">
      {number !== undefined && (
        <span
          aria-hidden
          className="flex size-6 shrink-0 items-center justify-center rounded-full border border-line bg-surface-2 text-[13px] font-semibold"
        >
          {number}
        </span>
      )}
      <h3 id={id} className="flex items-center gap-1.5 text-[15px] font-semibold">
        {title}
      </h3>
      <Badge tone={label.tone} mark={label.mark ?? true}>
        {label.text}
      </Badge>
    </div>
  )
}

/**
 * 問題の設定で選んだモデルと層が, 今の定義に入っていないことの通知. 画面の帯はダイアログの後ろに隠れ,
 * 単独の起動では出ないので, ダイアログの中にも出す. 使う人が承知で変えることもあるので, 止めない
 */
function BaseWarning({
  notice,
  example,
  opening,
  onTemplate,
}: {
  notice: BaseNotice
  /** 役割に合うテンプレートの名前 (無ければ null) */
  example: string | null
  /** テンプレートを読んでいる間 (押し直しを止める) */
  opening: boolean
  onTemplate: () => void
}) {
  return (
    <StepWarning label="問題の設定で選んだモデルと層" badge="選んだ層と違う" text={notice.text}>
      {notice.restart && example !== null && (
        <Button disabled={opening} onClick={onTemplate}>
          {opening ? '開いています…' : `テンプレート ${example} から始める`}
        </Button>
      )}
    </StepWarning>
  )
}

/** 長い説明を畳む「詳しく」(閉じた details) */
function More({ children }: { children: ReactNode }) {
  return (
    <details className="text-[13px] text-ink-2">
      <summary className="cursor-pointer text-ink-2 select-none hover:text-ink">詳しく</summary>
      <div className="mt-2 space-y-2 text-xs text-ink-3">{children}</div>
    </details>
  )
}

/** データセットの欄に入れる場所 (chosen は一覧から問題の設定を選んだ場合) */
type Suggestion = { path: string | null; chosen: boolean }

/**
 * ML-Studio で選んだ問題の設定の, 保存場所の一覧の 1 件 (entry は保存場所にあれば. reason は使えない理由.
 * pending は一覧を読んでいる間)
 */
type StageProblem = {
  project: string
  entry: ProblemEntry | null
  reason: string | null
  pending: boolean
}

/**
 * ML-Studio で選んだ問題の設定 (識別子) を, 保存場所の一覧 (`GET /problems`) の場所の親のディレクトリの
 * 名前で探す. 選んでいなければ null
 */
function useStageProblem(): StageProblem | null {
  const api = useApi()
  const { project } = useStage()
  const problems = useQuery({
    queryKey: ['problems'],
    queryFn: api.listProblems,
    enabled: project !== null,
  })
  if (project === null) return null
  const base = { project, entry: null, reason: null, pending: false }
  if (problems.isPending) return { ...base, pending: true }
  if (problems.error) {
    return { ...base, reason: `問題の一覧を読めません。${problems.error.message}` }
  }
  const list = problems.data
  const entry = list.problems.find((item) => problemIdOf(item.path) === project) ?? null
  if (!entry) {
    // 一覧に無い問題は名前が分からないので, 見分けるために識別子のまま出す
    return {
      ...base,
      reason: list.error ?? `問題の保存場所（${list.root}）に問題 ${project} はありません。`,
    }
  }
  if (!entry.usable) return { ...base, entry, reason: entry.reason ?? '使えません' }
  return { ...base, entry }
}

/** ML-Studio で選んだ問題の設定の名前か, 使えない理由 (ダイアログの頭に出す) */
function StageProblemNote({ stage }: { stage: StageProblem }) {
  const titleId = useId()
  return (
    <section
      aria-labelledby={titleId}
      className="space-y-1 rounded-lg border border-line bg-surface-2 px-3 py-2"
    >
      <h3 id={titleId} className="text-sm font-semibold">
        選んだ問題
      </h3>
      {stage.pending && <Spinner />}
      {/* 識別子は使う人には意味が無いので, 名前だけを出す */}
      {stage.entry && <p className="text-sm">{stage.entry.name}</p>}
      {stage.reason ? (
        <p role="alert" className="flex flex-wrap items-center gap-2 text-[13px]">
          <Badge tone="warn">使えません</Badge>
          <span>{withoutEnd(stage.reason)}。下の一覧か欄で場所を選べます。</span>
        </p>
      ) : (
        stage.entry && (
          <p className="text-[13px] text-ink-3">
            この問題の記録のデータセットと保存先を、下の欄の既定にします。
          </p>
        )
      )}
    </section>
  )
}

/**
 * ML-Pathfinder の保存場所にある問題の設定の一覧. 押すとその問題の設定を選ぶ.
 * 使えないもの (プロジェクトを書き出していないなど) も理由を付けて並べる
 */
function StoredProblems({
  picked,
  open,
  onPick,
}: {
  /** 選んだ問題の設定の場所 */
  picked: string | null
  /** 開いておくか (場所を選ぶ入り口のとき) */
  open: boolean
  onPick: (path: string) => void
}) {
  const short = useShortPath()
  const api = useApi()
  const problems = useQuery({ queryKey: ['problems'], queryFn: api.listProblems })
  const list = problems.data
  const titleId = useId()
  const reasonId = useId()
  return (
    <details open={open} className="group">
      <summary className="cursor-pointer select-none">
        <h3 id={titleId} className="inline text-[15px] font-semibold">
          問題から選ぶ
        </h3>
      </summary>
      <section aria-labelledby={titleId} className="mt-2 space-y-2">
        <p className="text-[13px] text-ink-3">
          {STAGE_NAMES.problem}
          の段階で、学習のプロジェクトを書き出した問題を選べます。選ぶと、記録のデータセットと保存先を下の欄に入れます。役割に合うテンプレートは、新しく始めるときに開きます。
        </p>
        {problems.isPending && <Spinner />}
        {problems.error && <ErrorBox error={problems.error} />}
        {list?.error && <ErrorBox error={list.error} live={false} />}
        {list && list.problems.length === 0 && !list.error && (
          <p className="text-xs text-ink-3">
            問題の保存場所（
            <span className="font-mono break-all" title={list.root}>
              {short(list.root)}
            </span>
            ）に問題がありません。下の欄に場所を書いて選べます。
          </p>
        )}
        {list && list.problems.length > 0 && (
          <ul
            aria-label={`${STAGE_NAMES.problem}の段階で保存した問題`}
            className="max-h-48 relative overflow-auto rounded-lg border border-line"
          >
            {list.problems.map((item, index) => (
              <li key={item.path}>
                <button
                  type="button"
                  onClick={() => onPick(item.path)}
                  // 使えないものは理由を出して選べなくする
                  disabled={!item.usable}
                  aria-pressed={picked === item.path}
                  aria-describedby={item.reason ? `${reasonId}-${index}` : undefined}
                  className={clsx(
                    'flex w-full items-start gap-2 px-3 py-1.5 text-left text-sm hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-70',
                    picked === item.path && 'bg-accent-soft',
                  )}
                >
                  <ClipboardList size={14} className="mt-0.5 shrink-0 text-accent" aria-hidden />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate font-medium">{item.name}</span>
                    <span
                      className="block truncate font-mono text-xs text-ink-3"
                      title={item.project ?? item.path}
                    >
                      {short(item.project ?? item.path)}
                    </span>
                    {item.reason && (
                      <span id={`${reasonId}-${index}`} className="block text-xs text-warning-text">
                        {item.reason}
                      </span>
                    )}
                    {item.usable && item.example && (
                      <span className="block text-xs text-ink-2">
                        テンプレート: <span className="font-mono">{item.example}</span>
                      </span>
                    )}
                    {item.usable && !item.dataset && (
                      <span className="block text-xs text-ink-2">
                        データセットの記録がありません（保存先だけ入れます）。
                      </span>
                    )}
                  </span>
                  <span className="shrink-0 text-xs text-ink-3">
                    {item.updated_at?.slice(0, 16).replace('T', ' ')}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </details>
  )
}

/**
 * 学習の実験に残った定義のコピー (model_spec.yaml) を選んで開く欄 (「定義を開く」のダイアログの中)
 *
 * 候補を比べて選んだ定義を, 開いた後に「プロジェクトに保存」で models/ に名前を付けて保存するため.
 * 探したプロジェクトの場所は, 「プロジェクトに保存」の欄にも入るように保存する
 */
export function ExperimentCopies({
  onOpen,
  opening,
  openError,
}: {
  /** コピーを開く (場所は探したプロジェクト, run と root は一覧の run と保存場所) */
  onOpen: (path: string, run: string, root: string) => void
  /** 開いている間 (押し直しを止める) */
  opening: boolean
  /** コピーを開けなかったエラー (この欄の中に出す) */
  openError: unknown
}) {
  const short = useShortPath()
  const api = useApi()
  const states = useStateNames()
  const [path, setPath] = useState(() => remembered(PROJECT_KEY))
  // ML-Studio で選んだ問題の設定のプロジェクトの場所 (この欄に打つ前だけ欄に入れる)
  const stagePath = useStageProblem()?.entry?.project ?? null
  const [touched, setTouched] = useState(false)
  const [seenStage, setSeenStage] = useState<string | null>(null)
  if (stagePath === null && seenStage !== null) setSeenStage(null)
  if (stagePath !== null && stagePath !== seenStage && !touched) {
    setSeenStage(stagePath)
    setPath(stagePath)
  }
  // 探した場所と結果 (場所を書き換えたら探し直す)
  const [found, setFound] = useState<{ path: string; value: ExperimentList } | null>(null)
  const titleId = useId()
  const reasonId = useId()
  const search = useMutation({
    mutationFn: (text: string) => api.listExperiments(text),
    onSuccess: (value, text) => {
      remember(PROJECT_KEY, text)
      setFound({ path: text, value })
    },
    onError: () => setFound(null),
  })
  const list = found && found.path === path.trim() ? found.value : null
  return (
    <section aria-labelledby={titleId} className="space-y-2">
      <h3 id={titleId} className="mb-1 text-xs font-semibold text-ink-2">
        学習の実験の定義のコピー
      </h3>
      <form
        className="space-y-2"
        onSubmit={(event) => {
          event.preventDefault()
          if (path.trim() && !search.isPending) search.mutate(path.trim())
        }}
      >
        <PathField
          label="学習のプロジェクトか問題"
          hint="実験（学習のプロジェクトで学習を動かした記録）に残った、学習に使った定義のコピーを開きます。開いた後に「データセットと学習のプロジェクト」の「学習のプロジェクトに保存」で、models/ の下の名前を付けて保存できます。"
          value={path}
          onChange={(value) => {
            setTouched(true)
            setPath(value)
          }}
          placeholder="/path/to/project"
        />
        <Button type="submit" disabled={!path.trim() || search.isPending}>
          {search.isPending ? '探しています…' : '実験を探す'}
        </Button>
      </form>
      {search.error && <ErrorBox error={search.error} />}
      {found !== null && !list && path.trim() && (
        <p className="text-xs text-warning-text">場所を書き換えました。探し直してください。</p>
      )}
      {list?.notes?.map((note) => (
        <p key={note} className="text-xs text-warning-text">
          {note}
        </p>
      ))}
      {list && list.experiments.length === 0 && (
        <p className="text-xs text-ink-3" title={list.roots.join(', ') || undefined}>
          {list.roots.length > 0
            ? `実験の保存場所（${list.roots.map((root) => short(root)).join('、')}）に実験がありません。`
            : '実験の保存場所がありません。'}
        </p>
      )}
      {list && list.experiments.length > 0 && (
        <ul
          aria-label="学習のプロジェクトの実験"
          className="max-h-60 relative overflow-auto rounded-lg border border-line"
        >
          {list.experiments.map((item, index) => (
            <li key={item.path}>
              <button
                type="button"
                onClick={() => onOpen(list.project, item.run, item.root)}
                // コピーの記録が無いか, 中身が記録と違うものは理由を出して選べなくする
                disabled={!item.usable || opening}
                aria-describedby={item.reason ? `${reasonId}-${index}` : undefined}
                className="flex w-full items-start gap-2 px-3 py-1.5 text-left text-sm hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-70"
              >
                <FlaskConical size={14} className="mt-0.5 shrink-0 text-accent" aria-hidden />
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-mono">{item.run}</span>
                  <span className="block truncate text-xs text-ink-3" title={item.spec ?? ''}>
                    定義: {item.spec ?? '-'}
                    {item.status ? ` · ${stateName(states, item.status)}` : ''}
                  </span>
                  {item.reason && (
                    <span id={`${reasonId}-${index}`} className="block text-xs text-warning-text">
                      {item.reason}
                    </span>
                  )}
                </span>
                <span className="shrink-0 text-xs text-ink-3">
                  {item.updated_at?.slice(0, 16).replace('T', ' ')}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
      {openError ? <ErrorBox error={openError} /> : null}
    </section>
  )
}

/**
 * データセットのディレクトリを書き, ML-EDA で読んだ入力と出す値の数を定義に入れる
 *
 * 入れた結果の通知は, 閉じるまでダイアログに出す
 */
function DatasetSection({
  spec,
  units,
  number,
  primary,
  onDone,
  done,
  disabled,
  waiting,
  suggested,
  problem,
  onApply,
  mismatch,
  warnings,
  opened,
  composed,
}: {
  /** 式で組み立てる課題か (入力と出力を式が決めるので, 作る欄の代わりに理由を出す) */
  composed: boolean
  /** 手順の番号 */
  number: number
  /** 次に押す手順か (ボタンを緑にする) */
  primary: boolean
  /** 入力と出力を定義に入れた */
  onDone: () => void
  /** 入力と出力を作った手順か (手順の状態と緑のボタンをダイアログの 1 か所で決めるため, 親が持つ) */
  done: boolean
  /** 今の定義の入力が, 記録のデータセットと形が合わないか (合わなければ true) */
  mismatch: boolean
  /** 今の定義と, 選んだモデルと層やデータセットの前処理との違いの注意 (無ければ何も描かない) */
  warnings: ReactNode
  /** 開いた同梱の例の定義 (選んだモデルと層を入れる先. 無ければ null) */
  opened: Spec | null
  /** 入れる先の本体の定義 (テンプレートのままかを照らす) */
  spec: Spec
  /** 部品の一覧 (学習済みのモデルのノードと, 後ろの部品を見分けるため) */
  units: Map<string, UnitSpec>
  /** 選べない理由 (部分モデルを編集している間. 選べる場合は null) */
  disabled: string | null
  /** 終わるのを待つ理由 (保存先の確認とテンプレートの読み込みの間. 先に作ると, 後から開いたテンプレートで消えるため. 待たないなら null) */
  waiting: string | null
  /** 学習のスクリプトが読むデータセットの場所 (問題の設定の記録か, 無ければ config の data.dataset. この欄に打つ前か, 一覧から問題の設定を選んだ場合に入れる) */
  suggested: Suggestion | null
  /** 最後に保存先を確かめた問題の設定のファイル (表の生成なら幅を符号化した行の幅に, 並べるなら入力の大きさを学習用のユーザーとアイテムの数に, 異常の検知なら度合いの決め方を, 効果を見積もるならデータセットの説明に無い処置の列と行の id の列の名前を, 価格の最適化ならデータセットの説明に無い値段, 原価, 商品の id と行の id の列の名前を, 需要の予測と発注なら出力の値の数にする学ぶ分位点の水準を読むため. 無ければ null) */
  problem: string | null
  /** 読んだ結果 (とテンプレートのままの定義を書き換えた結果) を定義に入れ, 知らせる文と入れたかを返す */
  onApply: (info: DatasetInputs, template: DatasetTemplate) => DatasetApplied
}) {
  const api = useApi()
  const { onStageChange } = useStage()
  const [path, setPath] = useState(() => remembered(DATASET_KEY))
  // この欄に打ったか (打った後は記録の場所で書き換えない)
  const [touched, setTouched] = useState(false)
  const [seen, setSeen] = useState(suggested)
  // 欄に入れた記録の場所 (保存するのは描画の後)
  const [applied, setApplied] = useState<string | null>(null)
  if (suggested !== seen) {
    setSeen(suggested)
    // 打つ前の欄だけを記録の場所にする (打った場所は, 読んだときに保存する).
    // 一覧から選んだ場合は, 打った後でも選んだ記録の場所にする
    if (suggested?.path && (!touched || suggested.chosen)) {
      setPath(suggested.path)
      setApplied(suggested.path)
      setTouched(false)
    }
  }
  // 欄に入れた記録の場所を, 次に開いたときにも出すように保存する
  useEffect(() => {
    if (applied) remember(DATASET_KEY, applied)
  }, [applied])
  const [result, setResult] = useState<DatasetApplied | null>(null)
  const titleId = useId()
  const disabledId = useId()
  const waitingId = useId()
  const hintId = useId()
  const state: StepState = disabled ? 'blocked' : done ? 'done' : primary ? 'next' : 'todo'
  // 定義に入れるのは mutate に渡した onSuccess (読んでいる間にダイアログを
  // 閉じた場合は入れない)
  const queryClient = useQueryClient()
  const read = useMutation({
    mutationFn: async ({ target, from }: { target: string; from: string | null }) => {
      const info = await api.datasetInputs(target, from)
      // 通知に出すテンプレートの引数の名前 (読めなければ引数の名前だけで通知する)
      const names = await queryClient
        .fetchQuery({ queryKey: ['names'], queryFn: api.names, staleTime: Infinity })
        .catch(() => null)
      const template = await adaptToDataset(api, spec, info, names?.args ?? {})
      const inferred = template.applied ? null : await inferBodies(api, spec, info, units, opened)
      return { info, template: { ...template, inferred } }
    },
  })
  if (composed) {
    return (
      <section aria-labelledby={titleId} className="space-y-3">
        <StepHeading
          id={titleId}
          number={number}
          title="データセットから入力と出力を作る"
          state="skip"
        />
        <p className="text-[13px] text-ink-2">
          この課題では、モデルが受け取るものと出すものを、問題の設定で書いた式が決めます。データセットから作らずに、そのまま保存できます。
        </p>
      </section>
    )
  }
  return (
    <section aria-labelledby={titleId} className="space-y-3">
      <StepHeading
        id={titleId}
        number={number}
        title="データセットから入力と出力を作る"
        state={state}
      />
      <form
        className="space-y-3"
        onSubmit={(event) => {
          event.preventDefault()
          if (path.trim() && !read.isPending && !disabled && !waiting) {
            setResult(null)
            read.mutate(
              { target: path.trim(), from: problem },
              {
                onSuccess: ({ info, template }, { target, from }) => {
                  remember(DATASET_KEY, info.path)
                  // 形の比べに使うデータセットの入力も新しくする (作り直したデータセットの形で比べるため).
                  // 今読んだ場所は読んだ結果をそのまま使い, もう一度読み終わるまで保存を待たせない. 前から
                  // 読んでいる途中なら取り消す (後で終わって, 古い形で置き換えないため)
                  const key = datasetInputsKey(target, from)
                  void queryClient.cancelQueries({ queryKey: key, exact: true })
                  queryClient.setQueryData(key, info)
                  void queryClient.invalidateQueries({
                    queryKey: ['dataset-inputs'],
                    predicate: ({ queryHash }) => queryHash !== hashKey(key),
                  })
                  const applied = onApply(info, template)
                  setResult(applied)
                  if (applied.applied) onDone()
                },
              },
            )
          }
        }}
      >
        <PathField
          label="データセットのフォルダ"
          hintId={hintId}
          value={path}
          onChange={(value) => {
            setTouched(true)
            setPath(value)
          }}
          placeholder="/path/to/project/outputs/dataset"
        />
        <Button
          type="submit"
          variant={primary ? 'primary' : 'secondary'}
          disabled={!path.trim() || read.isPending || disabled !== null || waiting !== null}
          aria-describedby={disabled ? disabledId : waiting ? waitingId : undefined}
        >
          {read.isPending ? '読んでいます…' : '入力と出力を作る'}
        </Button>
        {disabled && (
          <p id={disabledId} className="text-xs text-warning-text">
            {disabled}
          </p>
        )}
        {waiting && !disabled && (
          <p id={waitingId} className="text-xs text-ink-3">
            {waiting}
          </p>
        )}
        {/* 作った結果は画面の定義にだけあるので, 開き直した後などに合わなければ理由を出す */}
        {mismatch && !disabled && !read.isPending && (
          <p className="text-xs text-warning-text">
            今の定義の入力の形が、データセットと合いません。「入力と出力を作る」で作り直してください。
          </p>
        )}
      </form>
      {warnings}
      {read.error && <ErrorBox error={read.error} />}
      {/* 読み上げの欄は先に置いておき, 結果を入れる */}
      <div role="status" className="text-[13px]">
        {result && (
          <ul className="list-disc space-y-1 pl-5">
            {result.lines.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        )}
      </div>
      {/* 作り方か文の書き出しをやり直す案内の直後に, やり直す段階へ移るボタンを置く (ML-Studio の下だけ) */}
      {result?.backTo && onStageChange && (
        <Button variant="secondary" onClick={() => onStageChange(result.backTo!)}>
          {STAGE_NAMES[result.backTo]}の段階へ
        </Button>
      )}
      <More>
        <p id={hintId}>
          {STAGE_NAMES.data}の段階で書き出したフォルダ（dataset.yaml
          があるもの）の絶対パスです。ランキングの問題では、学習のスクリプトが読む反応の表のファイルです。入力の名前、形、型と、出力の大きさを定義に入れます。元に戻すで戻せます。
        </p>
        <p>
          作った入力と出力は、学習のプロジェクトに保存するまで、画面の定義にだけあります。済みかどうかは、今の定義の入力の形をデータセットと比べて決めます。保存する前に画面を開き直してテンプレートから始まった場合は、もう一度作ってください。
        </p>
        {problem && (
          <div className="space-y-1">
            <p>
              問題 <span className="font-mono break-all">{problem}</span>{' '}
              も渡します。問題の種類ごとに、次のように決めます。
            </p>
            <ul className="list-disc space-y-1 pl-5">
              <li>
                表の生成: 入力と出力の幅を、エンコード後の列数にします。数値の項目は 1
                列ずつ、カテゴリの項目は取りうる値の数を数えます。
              </li>
              <li>
                ランキング: 入力 user と item
                の大きさを、学習用の反応に出るユーザーとアイテムの数にします。学習用の反応は、時刻の順に分けたものです。
              </li>
              <li>
                異常の検知:
                異常スコアを距離で決める場合は、モデルの定義が要らないので何も変えません。
              </li>
              <li>
                効果の見積もり: 入力に入れない列（処置の列と、行を見分ける id
                の列）の名前を示します。
              </li>
              <li>
                価格の最適化:
                入力の最後に入る値段の列を示します。入力に入れない列（販売数、原価、商品のid、行を見分ける
                id）も示します。
              </li>
              <li>
                需要の予測と発注:
                出力の値の数を、学習する分位点の水準の数にします。水準は学習の設定にあればそれを、無ければ問題の水準を使います。
              </li>
            </ul>
            <p>列の名前は、データセットに書いていなければ問題から読みます。</p>
          </div>
        )}
      </More>
    </section>
  )
}

/** 問題の設定の役割に合うテンプレート (opened は開いたか) */
export type Template = {
  example: string
  problem: string | null
  opened: boolean
  reason: string | null
}

/**
 * 確かめたテンプレート. 開かなかった理由の代わりに, 確かめた保存先のパス (`target`) と, そこに定義が
 * あるかを持つ (確かめた保存先に書いたときだけ, 定義がある扱いにするため)
 */
type FoundTemplate = Omit<Template, 'reason'> & { target: string; exists: boolean }

/**
 * 問題の設定の役割に合うテンプレート (ML-ModelControl の同梱の例) の通知. 開いていなければ「テンプレートを開く」を出す
 */
export function TemplateNote({
  template,
  number,
  primary = false,
  folded = false,
  opening,
  error,
  onOpen,
}: {
  template: Template
  /** 手順の番号 (無ければ出さない) */
  number?: number
  /** 次に押す手順か (ボタンを緑にする) */
  primary?: boolean
  /** テンプレートを開くと部品の一覧を畳むか (ML-Studio で問題を選んでいるとき) */
  folded?: boolean
  /** テンプレートを読んでいる間 (押し直しを止める) */
  opening: boolean
  /** テンプレートを読めなかったエラー */
  error: unknown
  onOpen: () => void
}) {
  const titleId = useId()
  const from = template.problem ? `問題 ${template.problem} ` : '問題'
  return (
    <section aria-labelledby={titleId} className="space-y-2">
      <StepHeading
        id={titleId}
        number={number}
        title={
          <>
            <LayoutTemplate size={14} className="text-accent" aria-hidden />
            役割に合うテンプレート
          </>
        }
        state={template.opened ? 'done' : primary ? 'next' : 'optional'}
      />
      <p role="status" className="text-[13px]">
        {template.opened
          ? `${from}の役割に合うテンプレート ${template.example} を開きました。入力と出力はデータセットから作れます。`
          : `${from}の役割に合うテンプレート ${template.example} があります。${template.reason ? `${withoutEnd(template.reason)}。` : '今は新しく始める定義なので、押すとそのまま開きます。'}`}
      </p>
      {template.opened && folded && (
        <p className="text-[13px] text-ink-2">
          このテンプレートがおすすめの形なので、部品の一覧は畳みました。部品を足すときは、「調整する」を開き、キャンバスの左上の「部品の一覧を開く」で開きます。
        </p>
      )}
      {!template.opened && (
        <Button variant={primary ? 'primary' : 'secondary'} disabled={opening} onClick={onOpen}>
          {opening ? '開いています…' : `テンプレート ${template.example} を開く`}
        </Button>
      )}
      {error ? <ErrorBox error={error} /> : null}
    </section>
  )
}

/**
 * 役割に合うテンプレートが無い理由の通知 (書き出した数値の配列のデータセットの形に合うテンプレートが無いとき. 理由と,
 * 自分で組めば使えることは ML-Quest の理由を使ってバックエンドが作る)
 */
export function NoTemplateNote({ note }: { note: string }) {
  const titleId = useId()
  return (
    <section aria-labelledby={titleId} className="space-y-2">
      <StepHeading
        id={titleId}
        title={
          <>
            <LayoutTemplate size={14} className="text-accent" aria-hidden />
            役割に合うテンプレート
          </>
        }
        state="blocked"
      />
      <p role="status" className="text-[13px]">
        {note}
      </p>
    </section>
  )
}

/** 引き継いだ定義を読んだ結果 (opened は画面に開いたか. target と exists は FoundTemplate と同じ) */
type Inherited = CarriedRead & { opened: boolean; target: string; exists: boolean }

/** 引き継いだ定義が無い結果 (頼まれていない問題か, 保存場所に無い問題) */
const NOT_ASKED: CarriedRead = { carried: null, failure: null }

/**
 * 前の問題で選んだモデルの定義の通知. 引き継いだ定義はテンプレートの代わりに開き, 引き継がなかったときは
 * 理由を出す. 頼まれていない問題では何も出さない
 */
export function CarriedNote({
  read,
  opened,
  reason,
  number,
  primary = false,
  disabled = false,
  onOpen,
}: {
  read: CarriedRead
  /** 引き継いだ定義を画面に開いたか */
  opened: boolean
  /** 開かなかった理由 (無ければ null) */
  reason: string | null
  /** 手順の番号 (無ければ出さない) */
  number?: number
  /** 次に押す手順か (ボタンを緑にする) */
  primary?: boolean
  /** テンプレートを読んでいる間 (押させない) */
  disabled?: boolean
  onOpen: () => void
}) {
  const titleId = useId()
  const { carried, failure } = read
  if (!carried && failure === null) return null
  const usable = Boolean(carried?.spec)
  return (
    <section aria-labelledby={titleId} className="space-y-2">
      <StepHeading
        id={titleId}
        number={number}
        title={
          <>
            <History size={14} className="text-accent" aria-hidden />
            前の問題で選んだモデル
          </>
        }
        state={!usable ? 'none' : opened ? 'done' : primary ? 'next' : 'optional'}
      />
      <p role="status" className="text-[13px]">
        {!carried
          ? failure
          : !usable
            ? notCarriedText(carried)
            : opened
              ? `前の問題「${carried.name}」で選んだモデルの定義を開きました。入力と出力の大きさは、「入力と出力を作る」で今の問題のデータセットに合わせます。`
              : `前の問題「${carried.name}」で選んだモデルの定義があります。${reason ? `${withoutEnd(reason)}。` : ''}`}
      </p>
      {usable && !opened && (
        <Button variant={primary ? 'primary' : 'secondary'} disabled={disabled} onClick={onOpen}>
          前の問題のモデルの定義を開く
        </Button>
      )}
    </section>
  )
}

/**
 * データセットに合わせた後に残った, モデルの中で合わない所と, 次の選び方 (その部品を直すか,
 * テンプレートから始めるか)
 */
export function MisfitNote({
  misfits,
  example,
  opening,
  onFix,
  onTemplate,
}: {
  misfits: Misfit[]
  /** 役割に合うテンプレートの名前 (無ければ null) */
  example: string | null
  /** テンプレートを読んでいる間 (押し直しを止める) */
  opening: boolean
  /** 合わない部品を「調整する」で開く (部品の決まらない所は null) */
  onFix: (id: string | null) => void
  onTemplate: () => void
}) {
  const titleId = useId()
  // 「入力と出力を作る」の下に出るので, 出たときに見える所まで送る
  const ref = useRef<HTMLElement>(null)
  useEffect(() => {
    // 送る処理が値 (Promise) を返すブラウザーがあり, 返すと片付けの関数とみなされて画面が落ちる
    ref.current?.scrollIntoView?.({ block: 'nearest' })
  }, [])
  return (
    <section
      ref={ref}
      aria-labelledby={titleId}
      className="space-y-2 rounded-lg border border-line bg-surface-2 px-3 py-2 text-[13px]"
    >
      <div className="flex flex-wrap items-center gap-2">
        <h3 id={titleId} className="font-semibold">
          モデルの中で合わない所
        </h3>
        <Badge tone="fail">学習は失敗</Badge>
      </div>
      <p role="alert">
        入力と出力の大きさは今の問題のデータセットに合わせましたが、モデルの中に合わない所が残っています。直すか、テンプレートから始めるかを選んでください。
      </p>
      <ul className="list-disc space-y-1 pl-5">
        {misfits.map((item) => (
          <li key={`${item.id}:${item.text}`} className="[overflow-wrap:anywhere]">
            {item.label && <span className="font-mono font-semibold">{item.label}: </span>}
            {item.text}
          </li>
        ))}
      </ul>
      <div className="flex flex-wrap gap-2">
        <Button onClick={() => onFix(misfits[0]?.id ?? null)}>「調整する」で直す</Button>
        {example !== null && (
          <Button disabled={opening} onClick={onTemplate}>
            {opening ? '開いています…' : `テンプレート ${example} から始める`}
          </Button>
        )}
      </div>
    </section>
  )
}

/** 保存先の決め方の説明 */
/**
 * 保存先を画面の文に出す短い形. 学習のプロジェクトの下なら「学習のプロジェクトの models/model.yaml」,
 * そうでなければファイルの名前だけ (全体のパスはたたんだ「場所」の中に出す)
 */
function targetLabel(target: Pick<ProjectTarget, 'path' | 'project'>): string {
  const project = target.project?.replace(/\/+$/, '')
  if (project && target.path.startsWith(`${project}/`)) {
    return `学習のプロジェクトの ${target.path.slice(project.length + 1)}`
  }
  return target.path.split('/').pop() || target.path
}

function targetSource(target: ProjectTarget): string {
  if (target.source === 'name') {
    return `models/ の下の名前で決めた保存先です。config の model.spec は変えません。${STAGE_NAMES.train}の段階で、学習を起動するときに「モデルの定義の候補」から選べます。`
  }
  if (target.source === 'network') {
    return `モデル ${target.network} の定義の場所です。学習のスクリプトは、ここから読みます。`
  }
  if (target.source === 'problem') {
    return `問題${target.problem ? ` ${target.problem}` : ''} の記録の保存先です。`
  }
  return '学習のプロジェクトの既定の保存先です（configs/default/train.yaml の model.spec）。'
}

/**
 * プロジェクトに保存する要求 (saved は送る定義, accept は骨組みの約束かデータセットの形に合わなくても
 * 書くか, acceptPretrained は学習済みのモデルがデータセットの前処理と違っても書くか)
 */
type SaveRequest = {
  text: string
  named: string
  /** 選んだモデル (2 つ以上のモデルを学ぶ課題だけ) */
  network: string | null
  checkedPath: string
  overwrite: boolean
  saved: Spec
  accept: boolean
  acceptPretrained: boolean
  /** 送ったときの確認の番号 (保存の間に確かめ直したかを見分ける) */
  resolved: number
}

/**
 * 断られた所の種類ごとの, 欄の見出し, ラベル, 頭の 1 文, ボタンの文. 1 文が null なら
 * バックエンドの文をそのまま出す
 */
const REFUSALS: Record<
  ContractKind,
  { title: string; badge: string; tone: BadgeTone; lead: string | null; accept: string }
> = {
  contract: {
    title: '学習スクリプトのテンプレートに合わない所',
    badge: '保存せず',
    tone: 'warn',
    lead: null,
    accept: '直さずに保存',
  },
  dataset: {
    title: 'データセットと形が合わない所',
    badge: '学習は失敗',
    tone: 'fail',
    lead: '保存しませんでした。「入力と出力を作る」で作り直してから保存してください。',
    accept: '失敗すると分かったうえで保存',
  },
  pretrained: {
    title: 'データセットの前処理と違う学習済みのモデル',
    badge: '予測が悪くなる',
    tone: 'warn',
    lead: '保存しませんでした。「入力と出力を作る」を押すと、学習済みのモデルの名前とリビジョンをデータセットの前処理にそろえます。',
    accept: 'そろえずに保存',
  },
}

/** 音声の周波数がデータセットと違う所の id の終わり (バックエンドの rate_findings) */
const RATE_FINDING = '.sampling_rate'

/** 前処理が 2 度かかる所の id の終わり (バックエンドの inner_findings) */
const REPEATED_FINDING = '.inputs'

/**
 * 断られた所の種類の文. 音声の周波数の違いと, 前処理が 2 度かかる所は「入力と出力を作る」では
 * 直らないので, データセットを書き出し直す案内にする (他の違いもあれば, 両方の案内を出す)
 */
function refusalOf({ kind, findings }: ContractRefusal): (typeof REFUSALS)[ContractKind] {
  const refusal = REFUSALS[kind]
  if (kind !== 'pretrained') return refusal
  const count = (end: string) => findings.filter((item) => item.id.endsWith(end)).length
  const [rates, repeated] = [count(RATE_FINDING), count(REPEATED_FINDING)]
  const lead = [
    rates + repeated < findings.length ? refusal.lead : '保存しませんでした。',
    rates > 0 &&
      `データセットの音声の周波数がモデルに合いません。${STAGE_NAMES.data}の段階で、音声の周波数をモデルに合わせて書き出し直してください。`,
    repeated > 0 &&
      `学習済みのモデルの前処理が 2 度かかります。${STAGE_NAMES.data}の段階で、下のとおりに前処理を替えて書き出し直してください。`,
  ]
    .filter(Boolean)
    .join('')
  // 前処理が 2 度かかる所だけなら, 学習が止まることがある
  return repeated > 0 && repeated === findings.length
    ? {
        title: 'データセットの前処理と重なる部品',
        badge: '前処理が 2 度',
        tone: 'fail',
        lead,
        accept: '直さずに保存',
      }
    : { ...refusal, lead }
}

/**
 * 保存を断られた所 (直す場所と文) と, 直さずに保存するボタン. 骨組みの約束に合わない所は
 * バックエンドの文をそのまま出す. 列の予測でデータセットと形が合わない所 (学習が失敗する) と,
 * 学習済みのモデルがデータセットの前処理と違う所 (予測が悪くなる) は, 作り直す案内を先に出し,
 * バックエンドの文は「詳しく」に畳む
 */
function ContractFindings({
  contract,
  pending,
  onAccept,
}: {
  contract: ContractRefusal
  pending: boolean
  onAccept: () => void
}) {
  const titleId = useId()
  const refusal = refusalOf(contract)
  const { lead } = refusal
  return (
    <section
      aria-labelledby={titleId}
      className="space-y-2 rounded-lg border border-line bg-surface-2 px-3 py-2 text-[13px]"
    >
      <div className="flex flex-wrap items-center gap-2">
        <h4 id={titleId} className="font-semibold">
          {refusal.title}
        </h4>
        <Badge tone={refusal.tone}>{refusal.badge}</Badge>
      </div>
      {/* 要点はラベルと 1 文 */}
      <p role="alert">{lead ?? `保存しませんでした。${contract.message}`}</p>
      <ul className="list-disc space-y-1 pl-5">
        {contract.findings.map((item) => (
          <li key={`${item.id}:${item.message}`}>
            <span className="font-mono">{item.id}</span>: {item.message}
          </li>
        ))}
      </ul>
      <Button disabled={pending} onClick={onAccept}>
        {refusal.accept}
      </Button>
      {(lead !== null || contract.notes.length > 0) && (
        <More>
          {lead !== null && <p>{contract.message}</p>}
          {contract.notes.map((note, index) => (
            <p key={index}>{note}</p>
          ))}
        </More>
      )}
    </section>
  )
}

/**
 * プロジェクトのディレクトリか問題の設定を書き, 保存先を確かめてから定義を書く
 *
 * models/ の下の名前を書くと models/<名前>.yaml に書く (空なら既定の保存先). 既にある場合は上書きしてよいかを確かめる
 */
function ProjectSaveSection({
  number,
  primary,
  advance,
  warnings,
  unusedNote,
  onWrittenChange,
  spec,
  choice,
  onSaved,
  readInherited,
  onTarget,
  onFailed,
  onSavingChange,
  onResolvingChange,
  foreign,
  onForeignAccept,
  blocked,
  opened,
}: {
  /**
   * 2 つ以上のモデルを学ぶ課題で, 画面に開いているモデルの名前と問題の設定のファイル. この問題に
   * 保存する間は, models/ の下の名前の代わりに, このモデルの定義の場所に書く (ほかの課題は null)
   */
  opened: { problem: string; name: string } | null
  /** 保存させない理由 (データセットと形が合わず学習が失敗する定義など. 保存できる場合は null) */
  blocked: string | null
  /** 手順の番号 */
  number: number
  /** 次に押す手順か (保存先の確認か保存のボタンを緑にする) */
  primary: boolean
  /** 次の段階へのボタンが次に押すものか (緑にする. 選んだモデルと層を入れる手順が残っていれば偽) */
  advance: boolean
  /** 選んだモデルと層と, 今の定義の違いの注意 (次の段階へのボタンの上に出す. 無ければ何も描かない) */
  warnings: ReactNode
  /** 使っていない入力の注意 (保存のボタンと次の段階へのボタンの間に出す. 無ければ何も描かない) */
  unusedNote: ReactNode
  /** 今の定義を書いた通知を出しているかが変わった (書いた後は次の段階へのボタンを緑にする) */
  onWrittenChange: (written: boolean) => void
  /** 画面の定義が ML-Studio で選んだ問題と別の問題で作った物のときの, 両方の名前 */
  foreign: { from: string; to: string } | null
  /** 別の問題の物と知って保存すると決めた */
  onForeignAccept: () => void
  /** 保存する定義全体 */
  spec: Spec
  /** 一覧から選んだ問題の設定 (選ぶたびに新しい値. 欄に入れて保存先を確かめる) */
  choice: { path: string } | null
  /** 書いた (書いたファイルの場所, 書いた定義, 書く前に確かめた保存先のパス) */
  onSaved: (path: string, spec: Spec, checkedPath: string) => void
  /** 確かめた保存先の問題が, 前の問題から引き継いだ定義を読む (確認の一部として待つ) */
  readInherited: (target: ProjectTarget) => Promise<CarriedRead>
  /** 保存先を確かめた (記録のデータセットの場所をデータセットの欄に入れるため. chosen は一覧から選んだ場合. read は引き継いだ定義) */
  onTarget: (target: ProjectTarget, text: string, chosen: boolean, read: CarriedRead) => void
  /** 保存先の確認に失敗した (確かめた場所とデータセットの欄の候補を消すため) */
  onFailed: () => void
  /** 保存の途中かが変わった (途中はダイアログを閉じないため) */
  onSavingChange: (saving: boolean) => void
  /** 保存先を確認している途中かが変わった (途中は入力と出力を作らせないため) */
  onResolvingChange: (resolving: boolean) => void
}) {
  const short = useShortPath()
  const api = useApi()
  const stageValue = useStage()
  const { onStageChange, nextStage } = stageValue
  // 進みを読み直させてから ML-Studio の画面に知らせる
  const onProgressChange = useProgressChange(useQueryClient(), stageValue.onProgressChange)
  const [path, setPath] = useState(() => remembered(PROJECT_KEY))
  // models/ の下の名前 (空なら既定の保存先). 候補ごとに変えるので, 定義の名前ごとに覚えた名前から始める
  const [name, setName] = useState(() => rememberedModelName(spec.name ?? ''))
  // 確かめた保存先 (場所か名前を書き換えたら確かめ直す)
  const [target, setTarget] = useState<{
    path: string
    name: string
    network: string | null
    value: ProjectTarget
  } | null>(null)
  // 保存する場所が, モデルを選んで開いた問題なら, そのモデルの名前. models/ の下の名前は使わない
  const networkFor = (text: string) => (opened?.problem === text ? opened.name : null)
  const network = networkFor(path.trim())
  const named = network === null ? name.trim() : ''
  // 書いたファイルと確認の通知 (確かめ直すか保存し直すまで出す)
  // (warnings は学習済みのモデルのリビジョンを確かめられなかった警告)
  const [written, setWritten] = useState<{
    path: string
    notes: string[]
    warnings: string[]
    spec: Spec
  } | null>(null)
  // 骨組みの約束に合わない所で断られた保存 (定義と保存先が同じ間だけ出し, 直さずに保存できる)
  // (定義は中身で比べる. 親が描くたびに新しい値を渡すため)
  const [contract, setContract] = useState<
    ({ text: string; request: SaveRequest } & ContractRefusal) | null
  >(null)
  // 保存が 409 で確かめ直した理由 (次に確かめるまで出す)
  const [conflict, setConflict] = useState<string | null>(null)
  const titleId = useId()
  // 確かめた場所の保存先を, 既にある扱いにする
  const markExists = (text: string, named: string) =>
    setTarget((current) =>
      current && current.path === text && current.name === named
        ? { ...current, value: { ...current.value, exists: true } }
        : current,
    )
  const checked =
    target !== null &&
    target.path === path.trim() &&
    target.name === named &&
    target.network === network
      ? target.value
      : null
  // 最後に送った確認の番号 (確認が重なった場合に, 遅れて返った前の
  // 要求の結果で後の結果を上書きしないため. 送るのは resolveTarget だけ)
  const latest = useRef(0)
  const resolve = useMutation({
    mutationFn: async ({
      text,
      named,
      network,
    }: {
      text: string
      named: string
      network: string | null
      chosen: boolean
      id: number
      /** 保存の 409 で確かめ直す場合の理由 */
      reason?: string
    }) => {
      const value = await api.projectTarget(text, named, network)
      return { value, read: await readInherited(value) }
    },
    onSuccess: ({ value, read }, { text, named, network, chosen, id, reason }) => {
      if (id !== latest.current) return
      remember(PROJECT_KEY, text)
      setTarget({ path: text, name: named, network, value })
      setWritten(null)
      setContract(null)
      setConflict(reason ?? null)
      onTarget(value, text, chosen, read)
    },
    // 確認に失敗した場合は, 前に確かめた保存先 (と書いた通知) を消して
    // エラーだけを出す (再確認の通知を重ねず, 前の保存先のまま書かない)
    onError: (_error, { id }) => {
      if (id !== latest.current) return
      setTarget(null)
      setWritten(null)
      setContract(null)
      setConflict(null)
      onFailed()
    },
  })
  // 一覧から選んだ問題の設定を欄に入れ, 今の名前のまま保存先を確かめる
  // (欄は描画の中で, 確かめる要求は描画の後)
  // (最初から渡された選びも扱う. 一覧を読み込み済みで, 開いた最初の描画で選んだ場合)
  const [seenChoice, setSeenChoice] = useState<{ path: string } | null>(null)
  const [pending, setPending] = useState<{
    text: string
    named: string
    network: string | null
  } | null>(null)
  // (モデルの一覧を読み終えて, 開いているモデルが後から分かった場合も, そのモデルで確かめ直す)
  const [seenOpened, setSeenOpened] = useState(opened?.name ?? null)
  const renamed = (opened?.name ?? null) !== seenOpened
  if (choice !== seenChoice || renamed) {
    setSeenChoice(choice)
    setSeenOpened(opened?.name ?? null)
    if (choice && (choice !== seenChoice || path === choice.path)) {
      setPath(choice.path)
      const picked = networkFor(choice.path)
      setPending({
        text: choice.path,
        named: picked === null ? name.trim() : '',
        network: picked,
      })
    }
  }
  const { mutate: resolveMutate } = resolve
  useEffect(() => {
    onResolvingChange(resolve.isPending)
  }, [resolve.isPending, onResolvingChange])
  const resolveTarget = useCallback(
    (request: {
      text: string
      named: string
      network: string | null
      chosen: boolean
      reason?: string
    }) => {
      latest.current += 1
      resolveMutate({ ...request, id: latest.current })
    },
    [resolveMutate],
  )
  useEffect(() => {
    if (pending) resolveTarget({ ...pending, chosen: true })
  }, [pending, resolveTarget])
  const save = useMutation({
    mutationFn: ({
      text,
      named,
      checkedPath,
      overwrite,
      saved,
      accept,
      acceptPretrained,
      network,
    }: SaveRequest) =>
      api.saveProjectModel(
        text,
        named,
        saved,
        checkedPath,
        overwrite,
        accept,
        acceptPretrained,
        network,
      ),
    onSuccess: (saved, { text, named, network, saved: spec, checkedPath }) => {
      onSaved(saved.path, spec, checkedPath)
      // 次に同じ定義でダイアログを開いたときに, 書いた名前を欄に戻す. モデルを選んで書いた場合は
      // 名前を使っていないので, 覚えた名前も変えない
      if (network === null) rememberModelName(spec.name ?? '', named)
      // 学習のプロジェクトに書いたので, ML-Studio に進みを読み直させる
      onProgressChange()
      // 書いた後は既にある扱い (続けて保存すると上書きを確かめる). 保存の
      // 間に別の場所を確かめた場合は, その場所には付けない
      markExists(text, named)
      setWritten({
        path: saved.path,
        notes: saved.notes ?? [],
        warnings: saved.warnings ?? [],
        spec,
      })
    },
    onError: (error, request) => {
      // 骨組みの約束に合わない所は, 直す場所を出して書くかを任せる
      const found = contractDetail(error)
      if (found) {
        // 保存の間に保存先を確かめ直した場合は出さない (古い要求の結果のため)
        if (request.resolved !== latest.current) return
        setContract({ text: JSON.stringify(request.saved), request, ...found })
        return
      }
      // 確かめた後に保存先が変わったか, 別の所でファイルが作られた (409)
      // 場合は, 保存先を確かめ直して理由を出す (確かめていない保存先と,
      // 既にあると知らせていないファイルに書かないため)
      if (!(error instanceof ApiError) || error.status !== 409) return
      const { text, named, network } = request
      resolveTarget({ text, named, network, chosen: false, reason: error.message })
    },
  })
  useEffect(() => {
    onSavingChange(save.isPending)
  }, [save.isPending, onSavingChange])
  // 保存した後に「入力と出力を作る」などで定義を変えたら, 書いたファイルは今の定義でないので,
  // 済みにせず, もう一度保存する案内を出す
  const isWritten = written !== null && sameDefinition(written.spec, spec)
  useEffect(() => {
    onWrittenChange(isWritten)
  }, [isWritten, onWrittenChange])
  // 書いたら, 結果と次の段階へのボタンが見える所までダイアログの中を動かす (ダイアログは
  // ML-Studio の次にすることのバーを覆うので, 次の操作をダイアログの中で見せるため)
  const writtenRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (isWritten) writtenRef.current?.scrollIntoView?.({ block: 'nearest' })
  }, [isWritten])
  const blockedId = useId()
  const pathHintId = useId()
  const nameHintId = useId()
  // 断られた保存は, 同じ定義と同じ保存先の間だけ出す (定義を直したら消す)
  const specText = useMemo(() => JSON.stringify(spec), [spec])
  const shownContract =
    contract !== null &&
    contract.text === specText &&
    checked?.path === contract.request.checkedPath
      ? contract
      : null
  // 断られた後 (保存の間も含む) に定義を書き換えた場合は, 合わない所の代わりに保存し直す案内
  const staleContract =
    contract !== null && shownContract === null && checked?.path === contract.request.checkedPath
  // 「直さずに保存」で欄が消えた後の focus の移り先 (ダイアログの外に落とさないため)
  const statusRef = useRef<HTMLParagraphElement>(null)
  const requestSave = () => {
    if (!checked || blocked) return
    if (foreign) {
      const effect = checked.exists
        ? `${foreign.to} に記録した定義を上書きします。`
        : `${foreign.to} の記録として保存します。`
      if (
        !window.confirm(
          `画面の定義は問題「${foreign.from}」で作ったものです。問題「${foreign.to}」に保存しますか。${effect}`,
        )
      ) {
        return
      }
    }
    // 既にあるファイルの上書きは, ボタンの上の注意で知らせているので, ここでは確認ダイアログを出さない
    // (同じことを 2 回確認させないため). 画面で知らせていない, 別の問題への保存だけを上で確認する
    if (foreign) onForeignAccept()
    setWritten(null)
    setContract(null)
    setConflict(null)
    save.mutate({
      text: path.trim(),
      named,
      network,
      checkedPath: checked.path,
      overwrite: checked.exists,
      saved: spec,
      accept: false,
      acceptPretrained: false,
      resolved: latest.current,
    })
  }
  // 合わない所を残したまま, 断られた保存と同じ保存先に書く. 飛ばすのは断られた種類の確認だけ
  // (学習済みのモデルの比べは「そろえずに保存」でだけ飛ばし, 形の確認は飛ばさない. 逆も同じ)
  const acceptSave = () => {
    if (!shownContract) return
    setWritten(null)
    setContract(null)
    const pretrained = shownContract.kind === 'pretrained'
    save.mutate({
      ...shownContract.request,
      accept: shownContract.request.accept || !pretrained,
      acceptPretrained: shownContract.request.acceptPretrained || pretrained,
      resolved: latest.current,
    })
    statusRef.current?.focus()
  }
  return (
    <section aria-labelledby={titleId} className="space-y-3">
      <StepHeading
        id={titleId}
        number={number}
        title="学習のプロジェクトに保存"
        state={isWritten ? 'done' : primary ? 'next' : 'todo'}
      />
      <form
        className="space-y-3"
        onSubmit={(event) => {
          event.preventDefault()
          if (path.trim() && !resolve.isPending) {
            resolveTarget({ text: path.trim(), named, network, chosen: false })
          }
        }}
      >
        <PathField
          label="学習のプロジェクトか問題"
          hintId={pathHintId}
          value={path}
          onChange={setPath}
          placeholder="/path/to/project"
        />
        {network === null ? (
          <PathField
            label="models/ の下の名前"
            hintId={nameHintId}
            value={name}
            onChange={setName}
            placeholder="空なら既定の保存先（例: mlp）"
          />
        ) : (
          <p className="text-[13px]">
            モデル: <span className="font-semibold">{network}</span>
          </p>
        )}
        <Button
          type="submit"
          variant={primary && !checked ? 'primary' : 'secondary'}
          disabled={!path.trim() || resolve.isPending}
        >
          {resolve.isPending ? '確認しています…' : '保存先を確認する'}
        </Button>
      </form>
      {resolve.error && <ErrorBox error={resolve.error} />}
      {target !== null && !checked && path.trim() && (
        <p className="text-xs text-warning-text">
          場所か名前を書き換えました。保存先を確認し直してください。
        </p>
      )}
      {checked && (
        <div role="group" aria-label="保存先" className="space-y-2 text-sm">
          <p>保存先: {targetLabel(checked)}</p>
          <PlaceDetails path={checked.path} />
          <p className="text-xs text-ink-3">{targetSource(checked)}</p>
          {checked.source === 'name' && checked.default && (
            <p className="rounded-md border border-warning/30 bg-warning/5 px-3 py-2 text-xs text-warning-text">
              既定の保存先（記録か config の
              model.spec）と同じファイルです。保存すると既定の定義を上書きします。
            </p>
          )}
          {conflict && (
            <ErrorBox
              error={`保存しませんでした。${withoutEnd(conflict)}。保存先を確認し直したので、見直してからもう一度保存してください。`}
            />
          )}
          {checked.exists &&
            (written?.path === checked.path ? (
              <p className="text-xs text-ink-3">
                今保存したファイルがあります。もう一度保存すると上書きします。
              </p>
            ) : (
              <p className="rounded-md border border-warning/30 bg-warning/5 px-3 py-2 text-xs text-warning-text">
                既にファイルがあります。保存すると上書きします。
              </p>
            ))}
          <Button
            variant={primary && !blocked ? 'primary' : 'secondary'}
            disabled={save.isPending || blocked !== null}
            aria-describedby={blocked ? blockedId : undefined}
            onClick={requestSave}
          >
            {save.isPending ? '保存しています…' : 'この場所に保存'}
          </Button>
          {blocked && (
            <p id={blockedId} className="text-xs text-warning-text">
              {blocked}
            </p>
          )}
        </div>
      )}
      {unusedNote}
      {shownContract && (
        <ContractFindings contract={shownContract} pending={save.isPending} onAccept={acceptSave} />
      )}
      {staleContract && (
        <ErrorBox error="保存しませんでした。学習スクリプトのテンプレートに合わない所がありました。その後に定義を書き換えたので、もう一度保存してください。" />
      )}
      {save.error && !(save.error instanceof ApiError && save.error.status === 409) && (
        <ErrorBox error={save.error} />
      )}
      <p
        ref={statusRef}
        tabIndex={-1}
        role="status"
        title={written?.path}
        className="text-sm focus:outline-none"
      >
        {written ? `${short(written.path)} に保存しました。` : ''}
      </p>
      {/* 警告は通知より先に注意の色で出す (保存はできたが, 確かめていないことを見落とさないため) */}
      {written && written.warnings.length > 0 && (
        <ul className="list-disc space-y-1 rounded-md border border-warning/30 bg-warning/5 py-2 pr-3 pl-7 text-xs text-warning-text">
          {written.warnings.map((warning, index) => (
            <li key={index}>{warning}</li>
          ))}
        </ul>
      )}
      {written && written.notes.length > 0 && (
        <ul className="list-disc space-y-1 pl-5 text-xs text-ink-3">
          {written.notes.map((note, index) => (
            <li key={index}>{note}</li>
          ))}
        </ul>
      )}
      {written && !isWritten && (
        <p className="text-[13px] text-warning-text">
          保存した後に定義が変わりました。今の定義を学習に使うには、もう一度保存してください。
        </p>
      )}
      {isWritten && (
        <div ref={writtenRef} className="space-y-2 text-[13px]">
          {warnings}
          <p>{nextStepText(stageValue)}</p>
          {onStageChange && nextStage && (
            <Button
              variant={advance ? 'primary' : 'secondary'}
              onClick={() => onStageChange(nextStage)}
            >
              {STAGE_NAMES[nextStage]}の段階へ
            </Button>
          )}
        </div>
      )}
      <More>
        <p id={pathHintId}>
          {STAGE_NAMES.problem}
          の段階で書き出した学習のプロジェクトのフォルダか、問題のファイル（problem.yaml
          など）の絶対パスです。定義全体を、学習のスクリプトが読む場所に書きます。下の名前を書いた場合は、この学習のプロジェクトの
          models/&lt;名前&gt;.yaml に書きます。
        </p>
        <p id={nameHintId}>
          モデルの候補を並べる場合に、学習のプロジェクトの models/&lt;名前&gt;.yaml
          に書きます。名前は英数字、_、- で、64 文字までです。先頭に -
          は使えません。拡張子は書きません。同じ名前の .yml
          があればそこに書きます。空なら上の既定の保存先に書きます。config の model.spec
          は変えません。ここに書いた名前は、定義の「保存する名前」ごとに覚えます。同じ「保存する名前」でこのダイアログを開き直すと、欄に入ります。
          {STAGE_NAMES.train}
          の段階で、学習を起動するときに「モデルの定義の候補」から選びます。
        </p>
      </More>
    </section>
  )
}

/**
 * 問題の設定の一覧, データセットから入力と出力を作る欄, プロジェクトに保存する欄を並べたダイアログ
 *
 * プロジェクトの保存先を確かめると, その記録のデータセットの場所をデータセットの欄に入れる.
 * 一覧から問題の設定を選ぶと, 保存先を確かめ, データセットの欄も記録の場所にする
 */
export function ProjectDialog({
  spec,
  units,
  editing,
  fresh,
  dirty,
  onApply,
  onSaved,
  foreign,
  network,
  onForeignAccept,
  opened,
  onTemplate,
  onFix,
  unused,
  onPickInput,
  onClose,
}: {
  /** 画面の定義が ML-Studio で選んだ問題と別の問題で作った物のときの, 両方の名前 */
  foreign: { from: string; to: string } | null
  /** 2 つ以上のモデルを学ぶ課題で, 画面に開いているモデルの名前 (ほかの課題は null) */
  network: string | null
  /** 別の問題の物と知って保存すると決めた */
  onForeignAccept: () => void
  /** 保存する定義全体 */
  spec: Spec
  /** 部品の一覧 */
  units: Map<string, UnitSpec>
  /** 編集している部分モデルの名前 (本体なら null. データセットの入力は本体だけ) */
  editing: string | null
  /** 今の定義が新しく始める定義か (テンプレートをそのまま開いてよいか) */
  fresh: boolean
  /** 保存していない変更があるか (テンプレートを開く前に確かめる) */
  dirty: boolean
  /** データセットから読んだ結果 (とテンプレートのままの定義を書き換えた結果) を本体の定義に入れ, 知らせる文と入れたかを返す */
  onApply: (info: DatasetInputs, template: DatasetTemplate) => DatasetApplied
  /** プロジェクトに書いた (書いたファイルの場所と, 書いた定義) */
  onSaved: (path: string, spec: Spec) => void
  /** 開いた同梱の例の定義 (問題の設定で選んだモデルと層を入れる先. 無ければ null) */
  opened: Spec | null
  /** 問題の設定のテンプレート (同梱の例か, 前の問題から引き継いだ定義) を開き, 開いたかを返す (今の定義が, 読み込みを始めたときの定義 base から変わっていれば開かない. 開いた通知はこのダイアログに出す) */
  onTemplate: (spec: Spec, base: Spec, source: 'example' | 'carried') => boolean
  /** ダイアログを閉じて, 直す部品 (決まらなければ null) を「調整する」で開く */
  onFix: (id: string | null) => void
  /** 本体の定義の使っていない入力 */
  unused: UnusedInput[]
  /** ダイアログを閉じて, 使っていない入力を「調整する」のキャンバスで選ぶ */
  onPickInput: (input: UnusedInput) => void
  onClose: () => void
}) {
  const api = useApi()
  const queryClient = useQueryClient()
  const { project, onProjectChange } = useStage()
  const stage = useStageProblem()
  // 学習のスクリプトが読むデータセットの場所 (記録か config の data.dataset)
  const [suggested, setSuggested] = useState<Suggestion | null>(null)
  // 一覧から選んだ問題の設定と, 最後に保存先を確かめた場所
  const [choice, setChoice] = useState<{ path: string } | null>(null)
  // 最後に保存先を確かめた問題の設定のファイル (データセットの欄に渡す)
  const [problemPath, setProblemPath] = useState<string | null>(null)
  // ML-Studio で選んだ問題の設定を, 開いたときと ML-Studio で選び直したときに, 一覧から選んだのと同じく
  // 欄に入れる (followed は扱った ML-Studio での選択). 確かめてある保存先が既にその問題の設定の
  // ものなら入れ直さない (このダイアログが知らせた値が ML-Studio から返ってきた場合など)
  const [followed, setFollowed] = useState<string | null>(null)
  const stagePath = stage?.entry && stage.reason === null ? stage.entry.path : null
  if (project === null && followed !== null) setFollowed(null)
  if (project !== null && stagePath !== null && followed !== project) {
    setFollowed(project)
    if (problemPath !== stagePath) setChoice({ path: stagePath })
  }
  const [checked, setChecked] = useState<string | null>(null)
  // 最後に確かめた問題の設定のテンプレートと, 保存先に定義があるか (無ければ null)
  const [found, setFound] = useState<FoundTemplate | null>(null)
  // 最後に確かめた問題の設定の, 役割に合うテンプレートが無い理由 (テンプレートがあるか, 理由が無ければ null)
  const [noTemplate, setNoTemplate] = useState<string | null>(null)
  // 最後に確かめた問題の設定の, 前の問題から引き継いだ定義 (確かめていなければ null)
  const [inherited, setInherited] = useState<Inherited | null>(null)
  const carriedSpec = (inherited?.carried?.spec ?? null) as unknown as Spec | null
  const carriedReason =
    inherited && !inherited.opened
      ? templateReason({ fresh, dirty, exists: inherited.exists })
      : null
  // 開かなかった理由は, 描くたびに今の定義と保存先から決める (確かめた時点の理由を残すと,
  // 保存した後も「保存していない変更がある」と出るため)
  const template: Template | null = found && {
    example: found.example,
    problem: found.problem,
    opened: found.opened,
    reason: found.opened
      ? null
      : inherited?.opened
        ? '前の問題で選んだモデルの定義を開いたので開いていません'
        : templateReason({ fresh, dirty, exists: found.exists }),
  }
  // 最後に送ったテンプレートの読み込みの番号 (読み込みの間に別の問題の設定を確かめた
  // 場合に, 前のテンプレートを開かないため)
  const latestTemplate = useRef(0)
  // このダイアログで入力と出力を作ったか, 保存の結果を出しているか (手順のラベルと緑のボタン)
  // (入力と出力を作ったかは, 今の定義を記録のデータセットと比べた結果も見る. 作った結果は
  // 保存するまで画面の定義にだけあり, ダイアログを開き直すと datasetDone は消えるため)
  const [datasetDone, setDatasetDone] = useState(false)
  const [written, setWritten] = useState(false)
  // 最後に保存先を確かめた課題が, 式で組み立てる課題か. データセットの入力をそのままモデルに
  // 渡さないので, 入力の形は比べず, 入力と出力も作らせない (作ると, 式に合う定義が崩れるため)
  const [composed, setComposed] = useState(false)
  const datasetPath = composed ? null : (suggested?.path ?? null)
  const match = useDatasetMatch(datasetPath, problemPath, spec)
  // 選んだモデルと層を入れる前は, 形が合っていても作った扱いにしない (例の入力の形はレシピの既定の形と
  // 同じなので, 例のモデルと層のまま保存へ進めてしまうため)
  const baseNotice = useBaseNotice(datasetPath, problemPath, spec, units, opened)
  const baseWaiting = baseNotice?.waiting ?? false
  const repeatedSteps = useRepeatedSteps(datasetPath, problemPath, spec, units)
  const datasetMade =
    editing === null &&
    !baseWaiting &&
    (match.status === 'match' || (datasetDone && match.status !== 'mismatch'))
  // 引き継いだ定義のある問題では, 入力と出力を合わせた後に, モデルの中に合わない所が残っていないかを
  // 確かめる (「入力と出力を作る」が変えるのは, 入力に直につながる部品と最後の部品だけのため)
  const fitting = carriedSpec !== null && datasetMade
  const fit = useQuery({
    queryKey: ['check', spec],
    queryFn: () => api.check(spec),
    enabled: fitting,
    staleTime: Infinity,
  })
  const misfits = fitting && fit.data ? misfitsOf(fit.data, spec) : []
  // 形の合わない定義は, 学習が必ず失敗するので保存させない (保存先の確認は止めない). データセットを
  // 読んでいる間も, 合うかがまだ分からないので保存させない (読み終わりとボタンを押すのが重なって,
  // 押したことが消えることも無くすため). 読めなければ止めない
  const blocked =
    match.status === 'loading'
      ? 'データセットと入力の形が合うかを確認しています。合えば「この場所に保存」を押せるようになります。'
      : match.status === 'mismatch'
        ? 'データセットと入力の形が合わないので、このまま保存すると学習が失敗します。先に「入力と出力を作る」を押してください。'
        : fitting && fit.isPending
          ? 'モデルの中で合わない所が無いかを確認しています。無ければ「この場所に保存」を押せるようになります。'
          : misfits.length > 0
            ? 'モデルの中に合わない所があるので、このまま保存すると学習が失敗します。上で、直すか、テンプレートから始めるかを選んでください。'
            : null
  const load = useMutation({
    mutationFn: ({
      example,
    }: {
      example: string
      problem: string | null
      id: number
      /** 読み込みを始めたときの定義 */
      base: Spec
    }) => api.getExample(example),
    onSuccess: (model, { example, problem, id, base }) => {
      if (id !== latestTemplate.current) return
      // 読み込みの間に入力と出力を作るなどして定義が変わっていれば, 開かない (開かなかった
      // 理由は, 今の定義をもとに決まり, テンプレートの欄に出る)
      if (!onTemplate(model.spec as unknown as Spec, base, 'example')) return
      setFound((current) =>
        current
          ? { ...current, opened: true }
          : { example, problem, opened: true, target: '', exists: false },
      )
      setInherited((current) => current && { ...current, opened: false })
      // テンプレートで定義を置き換えたので, 入力と出力は作り直す
      setDatasetDone(false)
    },
  })
  // 学習のプロジェクトに保存している途中か
  const [saving, setSaving] = useState(false)
  const openTemplate = (example: string, problem: string | null) => {
    latestTemplate.current += 1
    load.mutate({ example, problem, id: latestTemplate.current, base: spec })
  }
  // 今の定義を捨ててよいかを確かめてからテンプレートを開く
  const chooseTemplate = () => {
    if (!template) return
    const question = templateConfirm({ fresh, dirty })
    if (question && !window.confirm(question)) return
    openTemplate(template.example, template.problem)
  }
  // 引き継いだ定義は読み終わっているので, 待たずに開く
  const chooseCarried = () => {
    const question = templateConfirm({ fresh, dirty, what: '前の問題のモデルの定義' })
    if (!carriedSpec || (question && !window.confirm(question))) return
    if (!onTemplate(carriedSpec, spec, 'carried')) return
    latestTemplate.current += 1
    load.reset()
    setInherited((current) => current && { ...current, opened: true })
    setFound((current) => current && { ...current, opened: false })
    setDatasetDone(false)
  }
  const readInherited = async (target: ProjectTarget): Promise<CarriedRead> => {
    const stored = queryClient.getQueryData<ProblemList>(['problems'])
    const known = stored?.problems.find((item) => item.path === target.problem_path)
    const id = known ? problemIdOf(known.path) : null
    if (id === null) return NOT_ASKED
    return queryClient.fetchQuery({
      queryKey: ['carried', id],
      queryFn: () => readCarried(api, id),
    })
  }
  // 保存先を確認している途中か
  const [resolving, setResolving] = useState(false)
  // 確認が済むとテンプレートを開くことがあるので, 開き終わるまで入力と出力を作らせない (選んだ問題を
  // 一覧から探している間も同じ. 探し終わると確認が始まるため)
  const waiting =
    resolving || stage?.pending
      ? '保存先を確認しています。終わると「入力と出力を作る」を押せます。'
      : load.isPending
        ? 'テンプレートを開いています。終わると「入力と出力を作る」を押せます。'
        : null
  // 次に押す手順 (緑のボタンは 1 つ). 書いた後は次の段階へのボタン (選んだモデルと層を入れずに
  // 書いたなら, 入れる手順). テンプレートは開かなかった理由の無いもの (読めずに開けなかったもの) だけを
  // 次にする (理由があれば開くかを選ぶ手順). 引き継いだ定義があれば, テンプレートより先に出す
  const openedAny = Boolean(template?.opened || inherited?.opened)
  const next: 'carried' | 'template' | 'dataset' | 'save' | 'stage' =
    written && !baseWaiting
      ? 'stage'
      : carriedSpec && !openedAny && carriedReason === null
        ? 'carried'
        : template && !openedAny && template.reason === null
          ? 'template'
          : !datasetMade && !composed && editing === null
            ? 'dataset'
            : 'save'
  const numbers = template || carriedSpec ? { dataset: 2, save: 3 } : { dataset: 1, save: 2 }
  // 手順の 1 番は, 引き継いだ定義とテンプレートのうち開いた方 (どちらも開いていなければ引き継いだ定義)
  const carriedFirst = carriedSpec !== null && !template?.opened
  const baseWarning = baseNotice && (
    <BaseWarning
      notice={baseNotice}
      example={template?.example ?? null}
      opening={load.isPending}
      onTemplate={chooseTemplate}
    />
  )
  return (
    // 保存の途中は閉じない (書いた結果を見せるため)
    <Dialog title="データセットと学習のプロジェクト" onClose={onClose} busy={saving}>
      <div className="space-y-6">
        {stage && <StageProblemNote stage={stage} />}
        {/* 単独の起動と, 選んだ問題が使えない場合は, 場所を選ぶ入り口なので開いておく */}
        <StoredProblems
          picked={checked}
          open={stage === null || stage.reason !== null}
          onPick={(path) => setChoice({ path })}
        />
        {inherited && (
          <CarriedNote
            read={inherited}
            opened={inherited.opened}
            reason={carriedReason}
            number={carriedFirst ? 1 : undefined}
            primary={next === 'carried'}
            disabled={load.isPending}
            onOpen={chooseCarried}
          />
        )}
        {template && (
          <TemplateNote
            template={template}
            number={carriedFirst ? undefined : 1}
            primary={next === 'template'}
            folded={project !== null}
            opening={load.isPending}
            error={load.error}
            onOpen={chooseTemplate}
          />
        )}
        {!template && noTemplate && <NoTemplateNote note={noTemplate} />}
        <hr className="border-line" />
        <DatasetSection
          number={numbers.dataset}
          primary={next === 'dataset'}
          onDone={() => setDatasetDone(true)}
          done={datasetMade}
          mismatch={match.status === 'mismatch'}
          warnings={
            <>
              {baseWarning}
              {repeatedSteps.map((text) => (
                <StepWarning
                  key={text}
                  label="データセットの前処理と重なる部品"
                  badge="前処理が 2 度"
                  text={text}
                />
              ))}
            </>
          }
          opened={opened}
          composed={composed}
          spec={spec}
          units={units}
          disabled={
            editing === null
              ? null
              : `部分モデル sub.${editing} を編集している間は選べません。データセットの入力は本体の入力なので、本体に戻ってから選んでください。`
          }
          waiting={waiting}
          suggested={suggested}
          problem={problemPath}
          onApply={onApply}
        />
        {misfits.length > 0 && (
          <MisfitNote
            misfits={misfits}
            example={template?.example ?? null}
            opening={load.isPending}
            onFix={onFix}
            onTemplate={chooseTemplate}
          />
        )}
        {fitting && fit.error && <ErrorBox error={fit.error} />}
        <hr className="border-line" />
        <ProjectSaveSection
          number={numbers.save}
          primary={next === 'save'}
          advance={next === 'stage'}
          warnings={baseWarning}
          unusedNote={<UnusedInputs inputs={unused} disabled={saving} onPick={onPickInput} />}
          blocked={blocked}
          onWrittenChange={setWritten}
          spec={spec}
          choice={choice}
          onSaved={(path, saved, checkedPath) => {
            // 確かめた保存先に書いたなら, そこには定義がある (開かなかった理由を合わせる). 保存の
            // 間に別の保存先を確かめた場合は付けない (まだ定義の無い保存先で, 既にあると出さないため)
            setFound((current) =>
              current && current.target === checkedPath ? { ...current, exists: true } : current,
            )
            setInherited((current) =>
              current && current.target === checkedPath ? { ...current, exists: true } : current,
            )
            onSaved(path, saved)
          }}
          foreign={foreign}
          opened={
            network !== null && stagePath !== null ? { problem: stagePath, name: network } : null
          }
          onForeignAccept={onForeignAccept}
          readInherited={readInherited}
          onTarget={(target, text, chosen, read) => {
            // 保存場所の別の問題の設定から決めた保存先なら, ML-Studio にその識別子を知らせる (保存場所に
            // あるかは, 記録を読んだ場所と一覧の場所 (どちらも実際のパス) で比べる. ML-Studio での選択と
            // 同じか, 前に確かめた保存先と同じ問題の設定なら知らせない)
            const stored = queryClient.getQueryData<ProblemList>(['problems'])
            const known = stored?.problems.find((item) => item.path === target.problem_path)
            const id = known ? problemIdOf(known.path) : null
            if (id !== null && id !== project && target.problem_path !== problemPath) {
              onProjectChange(id)
            }
            // 別の問題に替えたら, 入力と出力はその問題のデータセットで作り直す
            if ((target.problem_path ?? null) !== problemPath) setDatasetDone(false)
            setChecked(text)
            setProblemPath(target.problem_path ?? null)
            setSuggested({ path: target.dataset ?? null, chosen })
            setComposed(target.composed)
            // テンプレートは, 新しく始める場合だけ開く (今の定義も保存先の定義も上書きしない)
            const example = target.example ?? null
            setNoTemplate(example ? null : (target.example_note ?? null))
            // 前の問題から引き継いだ定義があれば, テンプレートの代わりに開く
            const carried = (read.carried?.spec ?? null) as unknown as Spec | null
            const action = templateAction({
              example: carried ? 'carried' : example,
              chosen,
              fresh,
              exists: target.exists,
            })
            latestTemplate.current += 1
            load.reset()
            setInherited({
              ...read,
              opened: carried !== null && action === 'open' && onTemplate(carried, spec, 'carried'),
              target: target.path,
              exists: target.exists,
            })
            if (!example || action === null) {
              setFound(null)
              return
            }
            const problem = target.problem ?? null
            setFound({
              example,
              problem,
              opened: false,
              target: target.path,
              exists: target.exists,
            })
            if (action === 'open' && carried === null) openTemplate(example, problem)
          }}
          onFailed={() => {
            setChecked(null)
            setProblemPath(null)
            setSuggested(null)
            setComposed(false)
            latestTemplate.current += 1
            load.reset()
            setInherited(null)
            setFound(null)
            setNoTemplate(null)
          }}
          onSavingChange={setSaving}
          onResolvingChange={setResolving}
        />
      </div>
    </Dialog>
  )
}
