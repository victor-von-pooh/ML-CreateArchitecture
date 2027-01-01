import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import {
  FileText,
  FolderOpen,
  FolderOutput,
  LogIn,
  LogOut,
  Moon,
  Network,
  Redo2,
  Save,
  Sun,
  Trash2,
  Undo2,
} from 'lucide-react'
import { useEffect, useId, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

import { useApi, type CheckResult, type DatasetInputs } from '../../api/client'
import {
  Badge,
  Button,
  Card,
  Dialog,
  ErrorBox,
  ExampleButton,
  FieldError,
  Spinner,
} from '../../components/ui'
import { describedBy } from '../../components/common-utils'
import { failedNodes, formatCount } from '../../lib/format'
import { danglingNodes, emptySpec, freshName, type Spec, type UnitSpec } from '../../lib/graph'
import { subgraphCheckTarget } from '../../lib/subgraph'
import { STAGE_NAME, STAGE_SUMMARY, useStage } from '../../lib/stage'
import { useTheme } from '../../lib/themeContext'
import { startsFresh } from '../../lib/template'
import type { UnusedInput } from '../../lib/issues'
import type { UrlDialog } from '../../lib/urlDialog'
import {
  ExperimentCopies,
  ProjectDialog,
  type DatasetApplied,
  type DatasetTemplate,
} from './ProjectDialogs'
import { DetailPane } from './Panes'
import { UnusedInputs } from './UnusedInputs'
import type { NodeLicense } from '../../lib/useLicenses'
import { ExampleWeights } from './WeightsPreview'

/** 文字の内容を表示し, コピーできる枠 */
function TextView({ text, fileName }: { text: string; fileName?: string }) {
  // コピーした結果 (クリップボードを使えない場合は理由)
  const [copied, setCopied] = useState<'done' | 'failed' | null>(null)
  // ファイルとして保存 (ブラウザのダウンロード)
  const download = () => {
    if (!fileName) return
    const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = fileName
    link.click()
    URL.revokeObjectURL(url)
  }
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-2">
        <Button
          variant="secondary"
          onClick={() => {
            void navigator.clipboard.writeText(text).then(
              () => setCopied('done'),
              () => setCopied('failed'),
            )
          }}
        >
          {copied === 'done'
            ? 'コピー済み'
            : copied === 'failed'
              ? 'コピーできません。下の文字を選んでコピーしてください。'
              : 'コピー'}
        </Button>
        {fileName && text && (
          <Button variant="secondary" onClick={download}>
            {fileName} をダウンロード
          </Button>
        )}
      </div>
      <pre className="relative overflow-auto rounded-md bg-surface-2 p-3 font-mono text-xs">
        {text}
      </pre>
    </div>
  )
}

/** 保存した定義か, 同梱した例を選んで開く */
function OpenDialog({
  onOpen,
  onOpenExperiment,
  opening,
  experimentError,
  onClose,
  onDeleted,
  openError,
}: {
  /** 開けなかったエラー (読めない YAML など. ダイアログの中に出す) */
  openError: unknown
  onOpen: (source: 'model' | 'example', name: string) => void
  /** 実験の定義のコピーを開く (path はプロジェクト, run は実験, root は保存場所) */
  onOpenExperiment: (path: string, run: string, root: string) => void
  /** 開いている間 */
  opening: boolean
  /** 実験のコピーを開けなかったエラー (実験の欄の中に出す) */
  experimentError: unknown
  onClose: () => void
  /** 保存した定義を消した後 (今開いている定義なら, 保存していない扱いにする) */
  onDeleted: (name: string) => void
}) {
  const api = useApi()
  const models = useQuery({ queryKey: ['models'], queryFn: api.listModels })
  const queryClient = useQueryClient()
  // 保存した定義を消す (確かめてから. 消した後は一覧を読み直す)
  const remove = useMutation({
    mutationFn: (name: string) => api.deleteModel(name),
    onSuccess: (_, name) => onDeleted(name),
    onSettled: () => void queryClient.invalidateQueries({ queryKey: ['models'] }),
  })
  const examples = useQuery({
    queryKey: ['examples'],
    queryFn: api.listExamples,
    staleTime: Infinity,
  })
  return (
    // 消す間は閉じない (結果を見せるため). 開く (読むだけ) 間は閉じてよい
    <Dialog title="定義を開く" onClose={onClose} busy={remove.isPending}>
      <h3 className="mb-1 text-xs font-semibold text-ink-2">保存した定義</h3>
      {models.isPending ? (
        <Spinner />
      ) : models.error ? (
        <ErrorBox error={models.error} />
      ) : models.data.length === 0 ? (
        <p className="mb-3 text-sm text-ink-3">保存した定義はまだありません。</p>
      ) : (
        <ul className="mb-4 divide-y divide-line">
          {models.data.map((model) => (
            <li key={model.name} className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => onOpen('model', model.name)}
                className="flex min-w-0 flex-1 items-center justify-between px-2 py-2 text-left hover:bg-surface-2"
              >
                <span className="font-mono text-sm">{model.name}</span>
                <span className="text-xs text-ink-3">{model.updated_at.replace('T', ' ')}</span>
              </button>
              <Button
                variant="ghost"
                icon={Trash2}
                disabled={remove.isPending}
                onClick={() => {
                  if (window.confirm(`保存した定義 ${model.name} を消しますか。元に戻せません。`)) {
                    remove.mutate(model.name)
                  }
                }}
                aria-label={`${model.name} を消す`}
                title={`${model.name} を消す`}
              />
            </li>
          ))}
        </ul>
      )}
      {remove.error && <ErrorBox error={remove.error} />}
      {openError ? <ErrorBox error={openError} /> : null}
      <h3 className="mb-1 text-xs font-semibold text-ink-2">同梱の例から始める</h3>
      {examples.isPending ? (
        <Spinner />
      ) : examples.error ? (
        <ErrorBox error={examples.error} />
      ) : (
        <ul className="divide-y divide-line">
          {examples.data.map((example) => (
            <li key={example.name}>
              <ExampleButton
                name={example.name}
                description={example.description}
                onClick={() => onOpen('example', example.name)}
              />
              <ExampleWeights weights={example.weights} />
            </li>
          ))}
        </ul>
      )}
      <hr className="my-4 border-line" />
      <ExperimentCopies onOpen={onOpenExperiment} opening={opening} openError={experimentError} />
    </Dialog>
  )
}

/**
 * 保存の通知 (画面の右下に出す). text は 1 文, title は通知に出したパスの全体,
 * warn はエラーを残したまま保存したか
 */
export type SavedNotice = { text: string; title?: string; warn?: boolean }

/**
 * 見出しの帯, ① 決める欄 (始め方とデータセットと学習のプロジェクト), ② 調整する欄の上の操作
 * (新規, 開く, 保存, 入力と出力の追加. adjustTarget に描く), ③ 詳しく見る欄 (detailTarget に描く)
 * と, それらが開くダイアログ. ② と ③ は Fold の中なので, 開くまで描く先が無い
 */
export function Toolbar({
  savedNotice,
  spec,
  units,
  whole,
  editing,
  fileName,
  dirty,
  inProject,
  check,
  checking,
  onChange,
  onLoad,
  onSaved,
  onSelect,
  center,
  onUndo,
  onRedo,
  onArrange,
  ownFile,
  onDeletedOwn,
  initialName,
  onNameChange,
  onSavingChange,
  onDataset,
  onProjectSaved,
  network,
  foreign,
  onForeignAccept,
  opened,
  onTemplate,
  onFix,
  unused = [],
  onPickInput,
  requestedDialog,
  autoRequested = false,
  onRequestedDialogDone,
  blocked = false,
  lead,
  children,
  adjustTarget = null,
  detailTarget = null,
  licenses = [],
}: {
  /** 前提が不足か (① に lead だけを出し, 始め方のボタンを出さない) */
  blocked?: boolean
  /** ① の頭に出すもの (残っている決めること, 前提が不足の文など) */
  lead?: ReactNode
  /** ① の始め方のボタンの下に出すもの (直すところ, 確認が要るライセンス) */
  children?: ReactNode
  /** ② 調整する欄の上の操作を描く先 (たたんで一度も開いていなければ null) */
  adjustTarget?: HTMLElement | null
  /** ③ 詳しく見る欄を描く先 (たたんで一度も開いていなければ null) */
  detailTarget?: HTMLElement | null
  /** 学習済みの重みを読むノードのライセンス (③ に確認の要らないものを出す) */
  licenses?: NodeLicense[]
  /** 保存した通知 (保存すると上の操作を作り直すので, 外で持つ. 無ければ null) */
  savedNotice: SavedNotice | null
  /** 画面で編集している定義 (部分モデルを編集している間はその部分モデル) */
  spec: Spec
  /** 部品の一覧 (出力ポートの数を見るため) */
  units: Map<string, UnitSpec>
  /** 保存と書き出しをする定義全体 */
  whole: Spec
  /** 編集している部分モデルの名前 (本体なら null) */
  editing: string | null
  fileName: string
  /** どこにも保存していない変更があるか (保存場所にも学習のプロジェクトにも無い. 保存の目印 *) */
  dirty: boolean
  /** 保存場所には保存していないが, 今の定義を学習のプロジェクトに書いた状態 */
  inProject: boolean
  check: CheckResult | undefined
  checking: boolean
  onChange: (spec: Spec) => void
  onLoad: (name: string, spec: Spec, source: 'model' | 'example' | 'experiment' | 'new') => void
  onSaved: (name: string, spec: Spec) => void
  onSelect: (id: string) => void
  center: (
    size?: { width: number; height: number },
    near?: { x: number; y: number },
  ) => { x: number; y: number }
  /** 元に戻す (戻せない場合は undefined) */
  onUndo?: () => void
  /** やり直す (やり直せない場合は undefined) */
  onRedo?: () => void
  /** 全てをつながりの深さで段に分けて並べ直す */
  onArrange: () => void
  /** 今の定義を開いた (か保存した) 保存した定義の名前 (新規と例は null) */
  ownFile: string | null
  /** 今開いている保存した定義を消した (保存していない扱いにする) */
  onDeletedOwn: () => void
  /** 保存する名前の欄の最初の値 (下書きから戻した名前. 無ければ fileName) */
  initialName?: string
  /** 保存する名前の欄を書き換えた (下書きに残すため) */
  onNameChange?: (name: string) => void
  /** 保存しているか (保存の間は下書きを戻す操作を止めるため) */
  onSavingChange?: (saving: boolean) => void
  /** データセットから読んだ入力と出す値の数 (とテンプレートのままの定義を書き換えた結果) を本体の定義に入れ, 知らせる文を返す */
  onDataset: (info: DatasetInputs, template: DatasetTemplate) => DatasetApplied
  /** 定義をプロジェクトに書いた (書いたファイルの場所と, 書いた定義) */
  onProjectSaved: (path: string, spec: Spec) => void
  /** 画面の定義が ML-Studio で選んだ問題と別の問題で作った物のときの, 両方の名前 (そうでなければ null) */
  foreign: { from: string; to: string } | null
  /** 2 つ以上のモデルを学ぶ課題で, 画面に開いているモデルの名前 (ほかの課題は null) */
  network: string | null
  /** 別の問題の物と知って保存すると決めた (画面の定義を選んだ問題の物にする) */
  onForeignAccept: () => void
  /** 開いた同梱の例の定義 (問題の設定で選んだモデルと層を入れる先. 無ければ null) */
  opened: Spec | null
  /** 問題の設定の役割に合うテンプレート (同梱の例か, 前の問題から引き継いだ定義) を開く */
  onTemplate: (spec: Spec, base: Spec, source: 'example' | 'carried') => boolean
  /** 大きさの合わない部品 (決まらなければ null) を「調整する」で開く */
  onFix: (id: string | null) => void
  /** 本体の定義の使っていない入力 (① か, 開いている間は保存するダイアログに出す) */
  unused?: UnusedInput[]
  /** 使っていない入力を「調整する」のキャンバスで選ぶ */
  onPickInput: (input: UnusedInput) => void
  /** URL で頼まれた枠 (無ければ null). 作り直されても, 閉じるまでこの枠を開いておく */
  requestedDialog?: UrlDialog | null
  /** 頼まれた枠が, 進捗の次の操作から自動で頼んだものか (別の枠を開いている間は開かない) */
  autoRequested?: boolean
  /** 頼まれた枠を閉じた (頼みを外すため) */
  onRequestedDialogDone?: () => void
}) {
  const api = useApi()
  const queryClient = useQueryClient()
  const nameId = useId()
  const { theme, toggle } = useTheme()
  // ML-Studio に載せたときは, アプリの名前とライトモードとダークモードの切り替えを ML-Studio の上部のバーが持つ
  const { embedded, project } = useStage()
  const [name, setName] = useState(initialName ?? fileName)
  // URL で頼まれた枠 (`?dialog=project`) は開いた状態で始める. 作り直されても開いたまま
  const [dialog, setDialog] = useState<'open' | 'yaml' | 'python' | 'project' | null>(
    requestedDialog ?? null,
  )
  // 描いた後に頼まれた枠 (同じ段階の中の行き先へ移る popstate) も開く. 頼みの変化を描く間に
  // コピーし, 開いた枠と頼みの通知が同じ描画でそろうようにする
  const [seenRequest, setSeenRequest] = useState(requestedDialog)
  if (requestedDialog !== seenRequest) {
    setSeenRequest(requestedDialog)
    // 自動で頼んだ枠は, ユーザーが別の枠を開いている間は開かない (開いている枠を閉じないため)
    if (requestedDialog === 'project' && (!autoRequested || dialog === null)) setDialog('project')
  }
  // 頼まれた枠を閉じたら (別の枠に替えたときも) 知らせる
  useEffect(() => {
    if (dialog !== 'project') onRequestedDialogDone?.()
  }, [dialog, onRequestedDialogDone])

  // 保存した時点の定義を, 保存していない変更の判定に使う
  const save = useMutation({
    mutationFn: (target: Spec & { name: string }) => api.saveModel(target.name, target),
    onSuccess: (summary, target) => {
      void queryClient.invalidateQueries({ queryKey: ['models'] })
      onSaved(summary.name, target)
    },
  })
  // 開いたものと違う名前で保存する場合, 同じ名前の保存した定義があれば
  // 上書きしてよいかを確かめる (一覧を読めない場合は確かめずに保存)
  // 確かめている間は保存のボタンを止め, 押した時点の名前で保存する
  const [asking, setAsking] = useState(false)
  const requestSave = async () => {
    const target = { ...whole, name }
    if (name !== ownFile) {
      setAsking(true)
      const models = await queryClient
        .fetchQuery({ queryKey: ['models'], queryFn: api.listModels, staleTime: 0 })
        .catch(() => [])
        .finally(() => setAsking(false))
      if (
        models.some((model) => model.name === target.name) &&
        !window.confirm(`保存した定義 ${target.name} があります。上書きしますか。`)
      ) {
        return
      }
    }
    save.mutate(target)
  }
  // 保存している間を外に知らせる (作り直す前に止まった場合も戻す)
  const pending = save.isPending || asking
  useEffect(() => {
    onSavingChange?.(pending)
    return () => onSavingChange?.(false)
  }, [pending, onSavingChange])
  const open = useMutation({
    mutationFn: ({
      source,
      target,
      project,
      root,
    }: {
      source: 'model' | 'example' | 'experiment'
      target: string
      /** 実験のコピーのプロジェクトと保存場所 */
      project?: string
      root?: string
    }) =>
      source === 'model'
        ? api.getModel(target)
        : source === 'experiment'
          ? api.openExperimentSpec(project ?? '', target, root ?? '')
          : api.getExample(target),
    onSuccess: (model, { source }) => {
      onLoad(model.name, model.spec as unknown as Spec, source)
      setDialog(null)
    },
  })
  const exported = useMutation({
    mutationFn: () => api.exportPython(whole, 'Model'),
  })

  // YAML は今の定義のもの. 部分モデルを編集している間の確認の結果は, 入力の
  // 形を本体で使う所の形に置き換えているので, 開いた時だけ書いたままの形で
  // 確かめ直す (形は推定しない)
  const subgraphYaml = useQuery({
    queryKey: ['yaml', spec, editing],
    queryFn: () => api.check(editing ? subgraphCheckTarget(spec, editing) : spec, false),
    enabled: dialog === 'yaml' && editing !== null,
  })
  const yamlText = editing ? subgraphYaml.data?.yaml : check?.yaml

  // 形を推定しなかった理由 (パラメータ数の上限か, 入力の例が大きすぎる場合)
  const notInferred = check?.estimated_only
    ? 'パラメータ数が上限を超えるので、形は推定していません。'
    : check?.issues.find((issue) => issue.code === 'input_too_large')?.message

  // エラーは, 定義のエラーと形の推定で失敗したノードの数
  const errors =
    (check?.issues ?? []).filter((issue) => issue.severity === 'error').length +
    failedNodes(check, spec).length
  const validName = /^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$/.test(name)

  // 入力と出力は, 使われていない名前で右下に追加
  // 入力は一番左のノードの左, 出力は一番右のノードの右 (流れの向きに合わせる)
  const placed = Object.values(spec.nodes).flatMap((node) =>
    node.ui?.x !== undefined && node.ui.y !== undefined ? [{ x: node.ui.x, y: node.ui.y }] : [],
  )
  const leftOf = () => {
    if (placed.length === 0) return undefined
    const first = placed.reduce((a, b) => (b.x < a.x ? b : a))
    return { x: first.x - 260, y: first.y }
  }
  const rightOf = () => {
    if (placed.length === 0) return undefined
    const last = placed.reduce((a, b) => (b.x > a.x ? b : a))
    return { x: last.x + 280, y: last.y }
  }

  const addInput = () => {
    const input = freshName(spec, 'input')
    onChange({
      ...spec,
      inputs: { ...spec.inputs, [input]: { shape: [4, 16], ui: center(undefined, leftOf()) } },
    })
    onSelect(input)
  }
  const addOutput = () => {
    const used = new Set([...Object.keys(spec.outputs), ...Object.keys(spec.ui?.outputs ?? {})])
    let index = 1
    while (used.has(`out${index}`)) index += 1
    const output = `out${index}`
    // どこにもつながっていないノードが 1 つだけで, 出力ポートが 1 つなら
    // それにつなぐ (出力ポートが複数の部品はポートを選ぶ必要がある)
    const dangling = danglingNodes(spec).filter(
      (name) => (units.get(spec.nodes[name]?.unit ?? '')?.outputs.length ?? 0) === 1,
    )
    onChange({
      ...spec,
      outputs: dangling.length === 1 ? { ...spec.outputs, [output]: dangling[0]! } : spec.outputs,
      ui: {
        ...spec.ui,
        outputs: { ...(spec.ui?.outputs ?? {}), [output]: center(undefined, rightOf()) },
      },
    })
    onSelect(`output:${output}`)
  }

  // 主な操作の強さ (ML-Studio で問題を選んでいる間は, 上部のバーのボタンを緑にするので枠のボタン)
  const mainVariant = embedded && project !== null ? 'secondary' : 'primary'

  // ② 調整する欄の上の操作 (新規, 開く, 保存, 元に戻す, 整列, 入力と出力の追加)
  const editBar = (
    <div className="flex flex-wrap items-center gap-2 pb-3 max-xl:gap-1">
      {/* 保存の結果が別の定義に反映されないよう, 保存の間は新規と開くを止める */}
      <Button
        variant="secondary"
        icon={FileText}
        disabled={save.isPending}
        onClick={() => {
          if (!dirty || window.confirm('保存していない変更を捨てて、新しい定義を作りますか。')) {
            onLoad('model', emptySpec(), 'new')
          }
        }}
        aria-label="新規"
        title="新規"
      >
        <span className="max-2xl:sr-only">新規</span>
      </Button>
      <Button
        variant="secondary"
        icon={FolderOpen}
        disabled={save.isPending}
        onClick={() => setDialog('open')}
        data-return="open"
        aria-label="開く"
        title="開く"
      >
        <span className="max-2xl:sr-only">開く</span>
      </Button>
      <label htmlFor={nameId} className="sr-only">
        保存する名前
      </label>
      <input
        id={nameId}
        value={name}
        onChange={(event) => {
          setName(event.target.value)
          onNameChange?.(event.target.value)
        }}
        aria-invalid={!validName}
        aria-describedby={describedBy(!validName && `${nameId}-error`)}
        className="h-8 w-40 rounded-md border border-line bg-bg px-2 font-mono text-xs max-2xl:w-28 max-xl:w-24 aria-[invalid=true]:border-critical"
      />
      {!validName && (
        <FieldError id={`${nameId}-error`}>名前は英数字、_、- で、64 文字までです。</FieldError>
      )}
      <Button
        icon={Save}
        data-save
        disabled={!validName || save.isPending || asking}
        onClick={() => void requestSave()}
        aria-describedby={describedBy(inProject && `${nameId}-in-project`)}
        title={
          validName
            ? inProject
              ? '今の定義は学習のプロジェクトに保存済みです。「保存」を押すと、アプリの保存場所 (モデルの定義の保存先) にも保存します。'
              : undefined
            : '名前は英数字、_、- にしてください。'
        }
      >
        保存{dirty ? ' *' : ''}
      </Button>
      {inProject && (
        <span id={`${nameId}-in-project`} className="max-2xl:sr-only">
          <Badge tone="done">学習のプロジェクトに保存済み</Badge>
        </span>
      )}
      <span className="mx-1 h-6 w-px bg-line max-xl:hidden" aria-hidden />
      <Button
        variant="ghost"
        icon={Undo2}
        disabled={!onUndo}
        onClick={onUndo}
        aria-label="元に戻す"
        title="元に戻す (Ctrl+Z、Mac は Cmd+Z)"
        aria-keyshortcuts="Control+Z Meta+Z"
      />
      <Button
        variant="ghost"
        icon={Redo2}
        disabled={!onRedo}
        onClick={onRedo}
        aria-label="やり直す"
        title="やり直す (Ctrl+Shift+Z、Mac は Cmd+Shift+Z)"
        aria-keyshortcuts="Control+Shift+Z Meta+Shift+Z Control+Y"
      />
      <Button
        variant="ghost"
        icon={Network}
        onClick={onArrange}
        title="つながりの順に左から右へ並べ直す (元に戻すで戻せる)"
      >
        <span className="max-2xl:sr-only">整列</span>
      </Button>
      <span className="mx-1 h-6 w-px bg-line max-xl:hidden" aria-hidden />
      <Button variant="secondary" icon={LogIn} onClick={addInput} title="入力を足す">
        <span className="max-2xl:sr-only">入力</span>
      </Button>
      <Button variant="secondary" icon={LogOut} onClick={addOutput} title="出力を足す">
        <span className="max-2xl:sr-only">出力</span>
      </Button>
      {save.error && (
        <div className="w-full">
          <ErrorBox error={save.error} />
        </div>
      )}
    </div>
  )

  return (
    <>
      <header className="border-b border-line bg-surface">
        {/* 見出しの帯: 段階の名前の見出し (ML-Studio に載せたときも 1 つの画面に h1 が 1 つ) と
            1 行の説明. 単独ではアプリの名前とライトモードとダークモードの切り替えも出す */}
        <div className="flex min-w-0 items-center gap-3 px-4 py-2">
          {!embedded && (
            <span className="text-[13px] font-semibold text-ink-3 max-2xl:hidden">
              ML-CreateArchitecture
            </span>
          )}
          <h1 className="shrink-0 text-[28px] leading-tight font-bold max-xl:text-xl">
            {STAGE_NAME}
          </h1>
          <p className="min-w-0 truncate text-[15px] text-ink-2 max-lg:hidden">{STAGE_SUMMARY}</p>
          {!embedded && (
            <span className="ml-auto">
              <Button
                variant="ghost"
                icon={theme === 'dark' ? Sun : Moon}
                onClick={toggle}
                aria-label="ダークモード"
                aria-pressed={theme === 'dark'}
                title={theme === 'dark' ? 'ライトモードにする' : 'ダークモードにする'}
              />
            </span>
          )}
        </div>
      </header>
      {/* ① 決める欄: 残っている決めること, 始め方と学習のプロジェクトへの保存, 直すところ */}
      <div className="px-3 pt-3">
        <Card title="決めること" name="決めること">
          <div className="space-y-3">
            {lead}
            {!blocked && (
              <div className="flex flex-wrap items-center gap-2">
                {/* 次にすることの入口. ML-Studio の次の操作の文にある名前で探せるようにする */}
                <Button
                  variant={mainVariant}
                  icon={FolderOutput}
                  onClick={() => setDialog('project')}
                  data-return="project"
                  aria-describedby={`${nameId}-project-hint`}
                >
                  データセットと学習のプロジェクト
                </Button>
                <Button
                  variant="secondary"
                  icon={FolderOpen}
                  disabled={save.isPending}
                  onClick={() => setDialog('open')}
                  data-return="start"
                >
                  同梱の例から始める
                </Button>
                <span id={`${nameId}-project-hint`} className="sr-only">
                  データセットから入力と出力を作り、学習のプロジェクトに保存します。
                </span>
                <div
                  className="ml-auto flex flex-wrap items-center gap-3 text-xs max-xl:gap-2"
                  aria-live="polite"
                >
                  {checking && <span className="text-ink-3">確認しています…</span>}
                  {/* 大きすぎて形を推定していない場合は, エラーが無くても知らせる */}
                  {!checking && notInferred && (
                    <span title={notInferred}>
                      <Badge tone="warn">形は未推定</Badge>
                    </span>
                  )}
                  <span>
                    <span>{editing ? `パラメータ数 (sub.${editing})` : 'パラメータ数'} </span>
                    <span
                      className="font-mono"
                      title={
                        check?.params != null ? `${check.params.toLocaleString()} 個` : undefined
                      }
                    >
                      {formatCount(check?.params)}
                    </span>
                  </span>
                  {/* 部品がまだ無い (新規の直後) は, エラーの数ではなく始め方を出す */}
                  {Object.keys(spec.nodes).length === 0 ? (
                    <Badge tone="todo">部品なし</Badge>
                  ) : (
                    <Badge tone={errors > 0 ? 'fail' : 'done'}>エラー {errors} 件</Badge>
                  )}
                </div>
              </div>
            )}
            {/* 保存するダイアログを開いている間は, その中 (学習へ進むボタンの近く) にだけ出す */}
            {!blocked && dialog !== 'project' && (
              <UnusedInputs inputs={unused} onPick={onPickInput} />
            )}
            {!blocked && children}
            {open.error && dialog !== 'open' && <ErrorBox error={open.error} />}
          </div>
        </Card>
      </div>
      {/* 保存の通知は, 操作をずらさないように画面の右下に出す. 状態のラベルと 1 文 */}
      <span
        role="status"
        title={savedNotice?.title}
        className={clsx(
          'fixed right-4 bottom-4 z-50 items-center gap-2 rounded-md border border-line bg-surface px-3 py-2 text-[13px] shadow-md',
          savedNotice ? 'flex' : 'hidden',
        )}
      >
        {savedNotice && (
          <>
            <Badge tone={savedNotice.warn ? 'warn' : 'done'}>
              {savedNotice.warn ? 'エラーあり' : '保存済み'}
            </Badge>
            <span>{savedNotice.text}</span>
          </>
        )}
      </span>
      {adjustTarget && createPortal(editBar, adjustTarget)}
      {detailTarget &&
        createPortal(
          <DetailPane
            spec={spec}
            check={check}
            noticed={unused.length > 0}
            licenses={licenses}
            codeActions={
              <>
                <Button variant="secondary" onClick={() => setDialog('yaml')} data-return="yaml">
                  YAML を見る
                </Button>
                <Button
                  variant="secondary"
                  onClick={() => {
                    exported.mutate()
                    setDialog('python')
                  }}
                  data-return="python"
                >
                  Python のコードを見る
                </Button>
              </>
            }
          />,
          detailTarget,
        )}
      {dialog === 'open' && (
        <OpenDialog
          onDeleted={(deleted) => {
            if (deleted === ownFile) onDeletedOwn()
          }}
          onOpen={(source, target) => {
            if (!dirty || window.confirm('保存していない変更を捨てて、定義を開きますか。')) {
              open.mutate({ source, target })
            }
          }}
          onOpenExperiment={(project, run, root) => {
            if (!dirty || window.confirm('保存していない変更を捨てて、実験の定義を開きますか。')) {
              open.mutate({ source: 'experiment', target: run, project, root })
            }
          }}
          opening={open.isPending}
          // 開けなかったエラーは, 開こうとした欄の中に出す
          experimentError={open.variables?.source === 'experiment' ? open.error : null}
          onClose={() => setDialog(null)}
          openError={open.variables?.source === 'experiment' ? null : open.error}
        />
      )}
      {dialog === 'yaml' && (
        <Dialog
          title={editing ? `YAML (部分モデル sub.${editing} の中身)` : 'YAML (保存する形)'}
          onClose={() => setDialog(null)}
        >
          <TextView
            text={yamlText || '定義を読めないので表示できません。'}
            fileName={yamlText ? `${editing ? editing : name || 'model'}.yaml` : undefined}
          />
        </Dialog>
      )}
      {dialog === 'python' && (
        <Dialog title="Python のコード" onClose={() => setDialog(null)}>
          {exported.isPending ? (
            <Spinner />
          ) : exported.error ? (
            <ErrorBox error={exported.error} />
          ) : (
            <>
              {failedNodes(check, spec).length > 0 && (
                <p className="mb-2 rounded-md border border-warning/30 bg-warning/5 px-3 py-2 text-xs text-warning-text">
                  定義の入力の形では、形の推定に失敗したノードか出力があります。このコードは、そのままでは動かない可能性が高いです。理由は、「決めること」の「直すところ」で確認してください。
                </p>
              )}
              <TextView
                text={exported.data?.code ?? ''}
                fileName={`${(name || 'model').replace(/-/g, '_')}.py`}
              />
            </>
          )}
        </Dialog>
      )}
      {dialog === 'project' && (
        <ProjectDialog
          spec={{ ...whole, name }}
          units={units}
          editing={editing}
          fresh={startsFresh(whole, dirty)}
          dirty={dirty}
          onApply={onDataset}
          onSaved={onProjectSaved}
          network={network}
          foreign={foreign}
          onForeignAccept={onForeignAccept}
          opened={opened}
          onTemplate={onTemplate}
          onFix={(id) => {
            setDialog(null)
            onFix(id)
          }}
          unused={unused}
          onPickInput={(input) => {
            setDialog(null)
            onPickInput(input)
          }}
          onClose={() => setDialog(null)}
        />
      )}
    </>
  )
}
