import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ReactFlowProvider, useReactFlow } from '@xyflow/react'
import { PanelLeftClose, PanelLeftOpen, PanelRightClose, PanelRightOpen } from 'lucide-react'
import { useCallback, useEffect, useEffectEvent, useId, useMemo, useRef, useState } from 'react'

import { ApiError, useApi, type ProblemList } from './api/client'
import { Badge, Button, ErrorBox, Fold, PageHeader, Spinner } from './components/ui'
import { Canvas } from './features/editor/Canvas'
import { Inspector } from './features/editor/Inspector'
import { Palette } from './features/editor/Palette'
import { DecideIssues, RemainingMark } from './features/editor/Panes'
import { useLicenses } from './lib/useLicenses'
import { Toolbar, type SavedNotice } from './features/editor/Toolbar'
import { SubgraphDialog } from './features/editor/SubgraphDialog'
import {
  addNode,
  emptySpec,
  pasteNode,
  SUBGRAPH_PREFIX,
  connectFrom,
  type NodeDef,
  type Spec,
  type UnitSpec,
} from './lib/graph'
import {
  embedSubgraph,
  removeSubgraph,
  subgraphUnits,
  subgraphUsers,
  subgraphView,
  makesCycle,
  placeholderUnits,
  forkSubgraph,
  subgraphOrigin,
  refreshSubgraph,
  usageShapes,
  withInputShapes,
  subgraphCheckTarget,
  writeSubgraph,
} from './lib/subgraph'
import { carriedText, useCarried } from './lib/carried'
import {
  applyDatasetInputs,
  baseDifference,
  datasetSummary,
  fillableExample,
  sameDefinition,
  type OpenedExample,
} from './lib/dataset'
import { useDebounced } from './lib/debounce'
import { failedNodes, formatTime, withoutEnd } from './lib/format'
import {
  clearDraft,
  clearScopeDrafts,
  draftKey,
  inScope,
  readDraft,
  scopeFields,
  useDraftWriter,
  writeDraft,
  type Draft,
  type DraftScope,
} from './lib/draft'
import { useHistory } from './lib/history'
import { useBaseNotice, useDatasetMismatch, useRecordedDataset } from './lib/datasetMismatch'
import { networkLabel, useNetworks } from './lib/networks'
import {
  isUnstarted,
  stillUnused,
  unusedInputs,
  withoutUnstarted,
  withoutUnused,
  type UnusedInput,
} from './lib/issues'
import { adjustSummary } from './lib/changes'
import { backStage, useProgress } from './lib/progress'
import {
  outsideStage,
  problemIdOf,
  STAGE_NAME,
  STAGE_NAMES,
  STAGE_SUMMARY,
  STATE_NAMES,
  useStage,
} from './lib/stage'
import { withStateVersion } from './lib/state'
import { clearUrlDialog, pathDialog, readUrlDialog } from './lib/urlDialog'
import { arrangeSpec, freeSpot, placeMissing, unitSize } from './lib/layout'
import { useShortPath } from './lib/useShortPath'
import { useEntryNames, useKindNames, useTaskNames } from './lib/useNames'

/** 記録した定義を開かなかった通知 */
const NOT_OPENED = 'この問題に記録した定義は開いていません (編集中の定義を残しました)。'

// ② の 3 列の幅がこれより狭いときは, 左右の欄をキャンバスの上に重ねて出す (両側の欄の
// 16rem と 20rem を並べても, キャンバスに 320px 以上を残すため)
const OVERLAY_WIDTH = 896
// 重ねて出す欄の形 (左右のボタンの下から始め, ボタンを覆わない)
const OVERLAY_PANEL =
  'absolute top-10 bottom-0 z-20 min-h-0 border-t border-line bg-surface shadow-lg'

/** モデルの定義を部品の一覧, キャンバス, 詳細で編集する画面 */
export function App() {
  return (
    <ReactFlowProvider>
      <Editor />
    </ReactFlowProvider>
  )
}

/** 編集の画面の本体 (キャンバスの表示範囲を使うので ReactFlowProvider の中) */
function Editor() {
  const short = useShortPath()
  const taskNames = useTaskNames()
  const entryNames = useEntryNames()
  const kindNames = useKindNames()
  const api = useApi()
  const units = useQuery({ queryKey: ['units'], queryFn: api.listUnits, staleTime: Infinity })
  // 定義は元に戻す・やり直すができる値で持つ
  const history = useHistory<Spec>(() => emptySpec())
  // 保存する定義 (whole) と, 画面で編集している定義 (spec. 部分モデルを
  // 編集している間はその部分モデル)
  const whole = history.value
  // 始めた定義 (開いた定義, テンプレート, 下書き, データセットから作った定義). 「調整する」のたたんだ行に,
  // ここから変えた項目の数を出す
  const [baseline, setBaseline] = useState<Spec>(() => withStateVersion(emptySpec()))
  const resetTo = (placed: Spec) => {
    history.reset(placed)
    setBaseline(placed)
  }
  // 開いた同梱の例の定義 (他の定義を開いたら null). 問題の設定で選んだモデルと層は, この定義のままの
  // ノードにだけ入れる (使う人の値を戻さないため). 例の値のまま保存しても, 後から入れられるように残す
  const [example, setExample] = useState<OpenedExample | null>(null)
  const opened = fillableExample(example, whole)
  // 最新の定義 (読み込みを待つ操作が, 待った後の定義を使うため)
  const latest = useRef(whole)
  useEffect(() => {
    latest.current = whole
  }, [whole])
  // 編集している部分モデルの並び (入れ子で開いた順. 空なら本体)
  const [editPath, setEditPath] = useState<string[]>([])
  // 元に戻すなどで部分モデルが無くなった場合は, あるところまでに戻す
  const missing = editPath.findIndex((name) => !whole.subgraphs?.[name])
  const validPath = missing < 0 ? editPath : editPath.slice(0, missing)
  if (validPath.length !== editPath.length) setEditPath(validPath)
  const editingName = validPath.at(-1) ?? null
  const setEditing = (name: string | null) => setEditPath(name === null ? [] : [name])
  const spec = useMemo(
    () => (editingName ? subgraphView(whole, editingName) : whole),
    [whole, editingName],
  )
  // 履歴に残す全ての変更で, バージョン 2 の項目 (凍結, 共有など) を使った定義は
  // バージョンを 2 に, バージョン 3 の項目 (引数に書いた部品) を使った定義はバージョンを 3 に
  // (部分モデルを写す, 写して分けるなどの変更も)
  const historySet = history.set
  const setHistory = useCallback(
    (next: Spec | ((current: Spec) => Spec), merge?: string) =>
      historySet(
        (current) => withStateVersion(typeof next === 'function' ? next(current) : next),
        merge,
      ),
    [historySet],
  )
  // 部分モデルを編集している間の変更は, 定義の中の部分モデルに反映する
  // (バージョン 2 とバージョン 3 の項目を使った定義は, そのバージョンに)
  const setSpec = useCallback(
    (next: Spec | ((current: Spec) => Spec), merge?: string) => {
      if (!editingName) {
        setHistory(next, merge)
        return
      }
      setHistory((current) => {
        if (!current.subgraphs?.[editingName]) return current
        const view = subgraphView(current, editingName)
        const value = typeof next === 'function' ? next(view) : next
        return writeSubgraph(current, editingName, value)
      }, merge)
    },
    [editingName, setHistory],
  )
  // 履歴の定義を, 画面で編集している形にしたもの
  const viewOf = useCallback(
    (target: Spec) =>
      editingName && target.subgraphs?.[editingName] ? subgraphView(target, editingName) : target,
    [editingName],
  )
  const [fileName, setFileName] = useState('model')
  // 今の定義を開いた (か保存した) 保存した定義の名前 (上書きの確認に使う)
  const [ownFile, setOwnFile] = useState<string | null>(null)
  // 保存した (か開いた) 時点の定義. 今の定義と比べて, 保存していない変更を判定
  const [saved, setSaved] = useState(() => JSON.stringify(emptySpec()))
  // 前に開いていた画面の, 保存していない定義の下書き (戻すか捨てるかを聞く)
  // (聞く対象は開いた問題の下書きだけ. 段に分けた問題では選んだ段の下書きだけ)
  const { project, part, onStageChange } = useStage()
  const [draft, setDraft] = useState<Draft | null>(() => readDraft({ project, part }))
  // 保存する名前の欄に打った, まだ保存していない名前 (下書きに残す. 開く,
  // 新規, 保存で消す) と, 名前の欄を作り直した回数 (開く, 新規, 下書きを
  // 戻すたびに作り直す)
  const [typedName, setTypedName] = useState<string | null>(null)
  const [nameEpoch, setNameEpoch] = useState(0)
  // 保存している間 (下書きを戻す操作を止めるため)
  const [saving, setSaving] = useState(false)
  const [selected, setSelected] = useState<string | null>(null)
  const flow = useReactFlow()
  // 定義を開いたときは, 層の名前が読める倍率で入力の側から見せる (頼んだ回数. キャンバスが
  // 新しいノードを描いて測ってから合わせる)
  const [fitRequest, setFitRequest] = useState(0)
  // 入力の側の代わりに見せるノード (使っていない入力を選んだとき)
  const [fitAround, setFitAround] = useState<string | null>(null)
  const showReadable = (around: string | null = null) => {
    setFitAround(around)
    setFitRequest((count) => count + 1)
  }
  // 部品を置いた回数 (キャンバスは, 増えたら読める倍率に合わせる頼みを取り下げる)
  const [placeRequest, setPlaceRequest] = useState(0)

  // 登録簿の部品に, 定義ごとの部分モデルの部品 (sub.<名前>) を加えたもの
  const baseUnits = useMemo(
    () => new Map((units.data ?? []).map((unit) => [unit.name, unit])),
    [units.data],
  )
  // 学習済みの重みを読むノードのライセンス (確認が要るものを ① に, 他を ③ に出す)
  const licenses = useLicenses(whole, baseUnits)
  // (使えない部品と登録されていない部品は, 定義からポートを推し量って線を描く)
  const unitsFor = useCallback(
    (target: Spec) => {
      const local = subgraphUnits(target)
      const withLocal =
        local.length === 0
          ? baseUnits
          : new Map([...baseUnits, ...local.map((unit) => [unit.name, unit] as const)])
      const placeholders = placeholderUnits(target, withLocal)
      if (placeholders.length === 0) return withLocal
      return new Map([...withLocal, ...placeholders.map((unit) => [unit.name, unit] as const)])
    },
    [baseUnits],
  )
  // 定義が落ち着いたら確認と形の推定 (前の結果は次が届くまで表示)
  // 部分モデルを編集している間は, その部分モデルを 1 つの定義として確かめる
  // (自分自身を除き, 中で使う部分モデルだけを持たせる)
  // 部分モデルを編集している間は, 本体も確かめて, 本体のエラー (ポートの名前を
  // 変えた場合など) を知らせ, 本体で使う所に入る形を部分モデルの入力の形に
  // する (本体の部分モデルを開いた場合)
  const debouncedWhole = useDebounced(whole, 500)
  // (形を使うのは本体の部分モデルを開いた場合だけなので, 入れ子では確認だけ)
  const inferWhole = validPath.length === 1
  const wholeCheck = useQuery({
    queryKey: ['check-whole', debouncedWhole, inferWhole],
    queryFn: () => api.check(debouncedWhole, inferWhole),
    enabled: editingName !== null,
    staleTime: Infinity,
  })
  const usage = useMemo(
    () =>
      editingName && validPath.length === 1
        ? usageShapes(whole, wholeCheck.data, editingName, unitsFor(whole))
        : null,
    [editingName, validPath.length, whole, wholeCheck.data, unitsFor],
  )
  const target = useMemo(
    () =>
      editingName
        ? withInputShapes(subgraphCheckTarget(spec, editingName), usage?.shapes ?? {})
        : spec,
    [spec, editingName, usage],
  )
  const debounced = useDebounced(target, 500)
  const check = useQuery({
    queryKey: ['check', debounced],
    queryFn: () => api.check(debounced),
    placeholderData: (previous) => previous,
    staleTime: Infinity,
  })

  // 前の確認の結果を出している間 (placeholderData と, 白紙の定義の結果のまま定義が落ち着くのを
  // 待つ間) は, 何も作っていない定義の確認の結果 (部品が無いなど) を除く. 最初の部品を置いた直後と,
  // 開いた直後にテンプレートを読み込んだ直後に, 前の白紙の結果がエラーとして出ないため
  const stale = check.isPlaceholderData || (debounced !== target && isUnstarted(debounced))
  const checkData = useMemo(
    () =>
      stale && check.data
        ? { ...check.data, issues: withoutUnstarted(check.data.issues) }
        : check.data,
    [stale, check.data],
  )

  // 使っていない入力は「決めること」と保存するダイアログで知らせ, 下の欄には重ねて出さない. 部分モデルを
  // 編集している間も本体で確かめ, 学習へ進む前に間に合うように, 時間のかかる形の推定はしない
  const wiring = useQuery({
    queryKey: ['unused-inputs', debouncedWhole],
    queryFn: async () =>
      unusedInputs(debouncedWhole, (await api.check(debouncedWhole, false)).issues),
    placeholderData: (previous) => previous,
    staleTime: Infinity,
  })
  const unused = useMemo(() => stillUnused(whole, wiring.data ?? []), [whole, wiring.data])
  const paneCheck = useMemo(
    () =>
      checkData && {
        ...checkData,
        issues: withoutUnused(checkData.issues, unused, editingName),
      },
    [checkData, unused, editingName],
  )

  const wholeErrors = editingName
    ? (wholeCheck.data?.issues ?? []).filter((issue) => issue.severity === 'error').length
    : 0

  const unitMap = useMemo(() => unitsFor(spec), [unitsFor, spec])
  // 部分モデルを編集している間は, 置くと循環になるもの (自分自身と, 中で
  // 自分を使う部分モデル) を部品の一覧に出さない
  const paletteUnits = useMemo(
    () => [
      ...subgraphUnits(spec).filter(
        (unit) => !editingName || !makesCycle(spec.subgraphs, editingName, unit.name),
      ),
      ...(units.data ?? []),
    ],
    [spec, units.data, editingName],
  )
  const [importing, setImporting] = useState(false)
  // 部品を探す欄に移る要求 (欄を開いた後に移るため, 回数で表す. 部品の一覧の
  // 読み込みの間に押した場合は, 読み込んだ後に移る)
  const [searchRequest, setSearchRequest] = useState(0)
  useEffect(() => {
    if (searchRequest === 0) return
    const search = document.querySelector<HTMLInputElement>('aside[aria-label="部品の一覧"] input')
    search?.focus()
    search?.select()
  }, [searchRequest, units.isPending])
  // 左右の欄を開いているか (狭い画面では最初から畳む)
  const [panels, setPanelsRaw] = useState(() => {
    const wide = typeof window === 'undefined' || window.innerWidth >= 1200
    return { left: wide, right: wide }
  })
  // 左右の欄をキャンバスの上に重ねて出すか (② の 3 列の幅が OVERLAY_WIDTH より狭いとき.
  // 測る前は false). 重ねる間は, 一度に開く欄を 1 つにする
  const [overlay, setOverlay] = useState(false)
  // 開く操作の中で読む写し (測ったときに overlay と一緒に書く)
  const overlayRef = useRef(false)
  // たたんだ ② を開くときに, 開こうとした欄 (① の行と / が指す). 開いた ② を
  // 最初に測ったときに読んで消す
  const requestedPanelRef = useRef<'left' | 'right' | null>(null)
  const setPanels = useCallback(
    (update: (current: { left: boolean; right: boolean }) => { left: boolean; right: boolean }) =>
      setPanelsRaw((current) => {
        const next = update(current)
        if (!overlayRef.current || !next.left || !next.right) return next
        // 重ねる間に両方が開くときは, 新しく開いた方だけを残す
        return next.left && !current.left
          ? { left: true, right: false }
          : { left: false, right: true }
      }),
    [],
  )
  // ② の 3 列を測る (② を開くたびに作り直すので, ref の関数で受ける)
  const [panesElement, setPanesElement] = useState<HTMLDivElement | null>(null)
  useEffect(() => {
    if (!panesElement) return
    // 前に測った結果 (null はまだ測っていない)
    let previous: boolean | null = null
    const measure = () => {
      const width = panesElement.clientWidth
      // 描いていない間 (幅 0) は決めない
      if (width === 0) return
      const narrow = width < OVERLAY_WIDTH
      // 開こうとした欄は, ② を開いて最初に測るときだけ使う
      const requested = previous === null ? requestedPanelRef.current : null
      if (previous === null) requestedPanelRef.current = null
      if (narrow && previous !== true) {
        // 重ねる幅で開いたときに両方を開いていれば畳む (開いたままの欄が図を覆わないため).
        // ただし開こうとした欄は残す. 並べる幅から狭めたときは, 1 つでも畳む
        const shrunk = previous === false
        setPanelsRaw((current) => {
          if (shrunk) return { left: false, right: false }
          if (!current.left || !current.right) return current
          return { left: requested === 'left', right: requested === 'right' }
        })
      }
      previous = narrow
      overlayRef.current = narrow
      setOverlay(narrow)
    }
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(measure)
    observer.observe(panesElement)
    return () => observer.disconnect()
  }, [panesElement])
  // ② 調整する欄と ③ 詳しく見る欄の中身を描く先 (Fold を開くまでは null)
  const [adjustTarget, setAdjustTarget] = useState<HTMLElement | null>(null)
  const [detailTarget, setDetailTarget] = useState<HTMLElement | null>(null)
  // 定義を開いた結果の通知 (問題に記録した定義を開いた, 開かなかった, 実験のコピーを開いた). ① に出す.
  // kind は, 消すときに見分ける目印 (save-hint: ② を開く前の Ctrl+S の案内)
  const [startNotice, setStartNotice] = useState<{
    text: string
    title?: string
    kind?: 'save-hint'
  } | null>(null)
  // ② を開いたら, Ctrl+S の案内だけを消す (案内した操作が済んだため. 他の通知は残す)
  const dropSaveHint = () =>
    setStartNotice((current) => (current?.kind === 'save-hint' ? null : current))
  // ② を開き直した回数 (① の直すところを押したときなどに, たたんでいれば開いて作り直す)
  const [adjustKey, setAdjustKey] = useState(0)
  // panel は, 開いた後に残す欄 (重ねる幅で両方の欄が開いていても, その欄は畳まない)
  const openAdjust = (panel: 'left' | 'right' | null = null) => {
    // 開いていれば作り直さない (部品の一覧の検索の文字などを残すため)
    if (adjustTarget?.isConnected && !adjustTarget.closest('[hidden]')) return
    requestedPanelRef.current = panel
    setAdjustKey((count) => count + 1)
    dropSaveHint()
  }
  // 保存した通知 (少しの間だけ上の操作に出す)
  const [savedNotice, setSavedNotice] = useState<SavedNotice | null>(null)
  // URL で頼まれた枠 (`?dialog=project`. ML-Studio の進みの次の操作). 上の操作が作り直されても
  // 開いておくため, ここで一度だけ読んで持ち, 閉じたら外す
  const [requestedDialog, setRequestedDialog] = useState(readUrlDialog)
  // 頼んだ枠が, 進捗の次の操作から自動で頼んだものか (下の autoDialog)
  const [autoRequested, setAutoRequested] = useState(false)
  const requestedDialogDone = useCallback(() => setRequestedDialog(null), [])
  useEffect(() => {
    // 読んだ後は引数を URL から外す (再読み込みで開き直さないため)
    clearUrlDialog()
    // 同じ段階の中の行き先へ移る (ML-Studio が部品を作り直さずに知らせる) ときも開く. 定義はそのまま
    const onPopState = () => {
      const value = readUrlDialog()
      if (value === null) return
      setAutoRequested(false)
      setRequestedDialog(value)
      clearUrlDialog()
    }
    window.addEventListener('popstate', onPopState)
    return () => window.removeEventListener('popstate', onPopState)
  }, [])
  // 部品の一覧に出す, 部分モデルの操作の結果の通知
  const [notice, setNotice] = useState<{ text: string; title?: string } | null>(null)
  const notify = (text: string) => setNotice({ text })
  const dirty = useMemo(() => JSON.stringify(whole) !== saved, [whole, saved])
  // 前提が足りない文と戻るボタンの元 (読めないときは何も出さない)
  const progress = useProgress(project)
  const back = backStage(progress?.back)
  // ML-Studio で選んだ問題の進捗 (`GET /api/progress`) で, 次の操作の `next.path` がこのダイアログ
  // (入力と出力を作って保存する) を指すなら, 段階を開いた後の最初の一度だけ開く. 前の段階の結果を
  // 受け取るだけの操作 (ダイアログを開くボタンを押す) をユーザーにさせないため. 閉じた後は, この
  // 画面の中では開き直さない (問題を替えたときは, 替えた先の問題で一度だけ開く). 記録するのはこの
  // 部品の中だけなので, ML-Studio で段階を開き直すと (部品を作り直す), 保存するまでは再び開く.
  // ユーザーが先に別のダイアログを開いていれば, 開かない (autoRequested を Toolbar に渡す)
  const [autoDialog, setAutoDialog] = useState<string | null>(null)
  if (project !== null && project !== autoDialog && pathDialog(progress?.next?.path) !== null) {
    setAutoDialog(project)
    setAutoRequested(true)
    setRequestedDialog('project')
  }
  // 問題に記録したデータセットの入力の形と今の定義の入力が違うときの通知
  const mismatch = useDatasetMismatch(project, whole)
  // 問題の設定で選んだ公開のモデルと層が, 今の定義に入っていないときの通知 (形の食い違いも
  // 「入力と出力を作る」で直すので, 同じ操作の案内は重ねない)
  const recorded = useRecordedDataset(project)
  const baseNotice = useBaseNotice(
    recorded.dataset,
    recorded.problem,
    whole,
    unitsFor(whole),
    opened,
  )
  const baseText = baseNotice && !(baseNotice.waiting && mismatch) ? baseNotice.text : null
  // 前の問題で選んだモデルの定義を, 引き継いだかと引き継がなかった理由 (頼まれていない問題は無し)
  const carriedRead = useCarried(project)
  // 画面の定義がどの問題のものか (最後に画面へ開いた問題. 問題を選んでいない間の定義は null).
  // 素早く替えたときに, 画面に開いていない問題の下書きへ別の問題の定義を書かないため
  const onScreen = useRef<string | null | undefined>(undefined)
  const [screenOwner, setScreenOwner] = useState<string | null | undefined>(undefined)
  const setOwner = (owner: string | null) => {
    onScreen.current = owner
    setScreenOwner(owner)
  }
  // 画面の定義が属する問題 (下書きを置く問題. 画面に開く前は ML-Studio で選んだ問題)
  const ownerScope = (owner: string | null | undefined): DraftScope => ({
    project: owner === undefined ? project : owner,
    part,
  })
  const screenScope = ownerScope(screenOwner)
  // 2 つ以上のモデルを学ぶ課題で, 選んで開いたモデル (選んでいなければ null. 初めのモデルを開く)
  const networks = useNetworks(project)
  const [chosenNetwork, setChosenNetwork] = useState<{ project: string; name: string } | null>(null)
  const chosenFor = (owner: string | null) =>
    chosenNetwork !== null && chosenNetwork.project === owner ? chosenNetwork.name : null
  const network = chosenFor(project) ?? networks?.first ?? null
  const [openingNetwork, setOpeningNetwork] = useState(false)
  const networkNoteId = useId()
  // 読む間は選ぶ欄を使えなくし, 開いた後は欄ごと作り直すので, 選んだ欄からフォーカスが外れる.
  // 続けて選べるよう, ほかの所に移っていなければ欄に戻す
  const networkSelect = useRef<HTMLSelectElement>(null)
  const networkRead = useRef(false)
  useEffect(() => {
    if (networkRead.current && !openingNetwork && document.activeElement === document.body)
      networkSelect.current?.focus({ preventScroll: true })
    networkRead.current = openingNetwork
  }, [openingNetwork])
  // 下書きに書く, 選んで開いたモデル
  const networkFields = (owner: string | null) => {
    const name = chosenFor(owner)
    return name === null ? {} : { network: name }
  }
  // 最後にプロジェクトに書いた定義と, 書いたときの画面の定義が属する問題 (書いていなければ null).
  // 書いたものと同じ定義 (保存する名前は除いて比べる) は, どこかに保存してある定義として扱う.
  // 保存の目印 (*) と捨ててよいかの確認を出さず, 下書きにも残さない (ML-Studio の中では
  // 「この場所に保存」が保存の操作で, 書いた定義は問題を開き直すと開くため). ML-Studio で問題の
  // 設定を替えた後は書いていないものとして扱う (別の問題のプロジェクトには書いていないため)
  const [projectSaved, setProjectSaved] = useState<{
    spec: Spec
    project: string | null
  } | null>(null)
  const unwritten = useMemo(
    () =>
      dirty &&
      (projectSaved === null ||
        projectSaved.project !== screenScope.project ||
        JSON.stringify({ ...whole, name: projectSaved.spec.name }) !==
          JSON.stringify(projectSaved.spec)),
    [dirty, whole, projectSaved, screenScope.project],
  )
  // 保存していない変更は, 少し待ってからブラウザに下書きとして残す (閉じたり
  // 読み込み直したりしても失わないように. 保存, 新規, 開く, 捨てるで消し, プロジェクトに
  // 書いた定義と同じ間は残さない).
  // 部品が外されるときと ML-Studio で選んだ問題の設定が替わるときは待たずに書く
  useDraftWriter(
    unwritten,
    {
      spec: whole,
      fileName,
      ...(typedName && typedName !== fileName ? { saveName: typedName } : {}),
      ownFile,
      ...networkFields(screenScope.project),
      ...scopeFields(screenScope),
    },
    draft,
    project,
  )

  // ML-Studio で選んだ問題が替わったら, 替える前の問題の保存していない定義をその問題の下書きに残し,
  // 替えた先の問題に記録した定義 (無ければ白紙) を開く. 最初に開いたときも, 書きかけも下書きも
  // 無ければ記録した定義を開く. 問題を選んでいない間は触らない
  const queryClient = useQueryClient()
  const lastProject = useRef<string | null | undefined>(undefined)
  const switchSeq = useRef(0)
  // 問題の名前 (一覧を読んでいなければ識別子)
  const problemName = (id: string) =>
    queryClient
      .getQueryData<ProblemList>(['problems'])
      ?.problems.find((item) => problemIdOf(item.path) === id)?.name ?? id
  // 読んだ定義 (無ければ白紙) を, どこも直していない定義として画面に開く. path は定義の場所
  // (null なら場所の無い白紙), notice は開いたことの通知
  const showRecorded = (
    path: string | null,
    found: Spec | null,
    notice: { text: string; title?: string } | null,
  ) => {
    const loaded = found ?? emptySpec()
    const placed = withStateVersion(placeMissing(loaded, unitsFor(loaded)))
    setProjectSaved(null)
    setTypedName(null)
    // 保存する名前の欄は, 名前を打っているときだけ作り直す (開く定義の名前が替わるときは
    // key の fileName で作り直すので, 開いている「データセットと学習のプロジェクト」のダイアログは
    // 閉じる. 名前が同じなら閉じない)
    if (typedName !== null) setNameEpoch((count) => count + 1)
    setOwnFile(null)
    setStartNotice(notice)
    resetTo(placed)
    setExample(null)
    setEditing(null)
    setSaved(JSON.stringify(placed))
    setFileName(
      path
        ?.split('/')
        .pop()
        ?.replace(/\.ya?ml$/, '') ?? 'model',
    )
    setSelected(null)
    showReadable()
  }
  const switchProject = useEffectEvent(async (before: string | null | undefined, after: string) => {
    const seq = ++switchSeq.current
    const mounting = before === undefined
    if (mounting) setOwner(after)
    const owner = onScreen.current
    // 画面の定義が替えた先の問題のものなら, 開き直さない (前に始めた読み込みも止める)
    if (!mounting && owner === after) return
    // 書きかけがある間は置き換えず, 記録した定義を開いていないことの通知. 最初に開いたときは,
    // 下書きがあっても記録した定義を開く (下書きは帯で聞き, 押したときだけの置き換え)
    // unwritten でなく dirty で見る. 学習のプロジェクトに書いた後の定義も, アプリの保存場所と
    // 違えば画面の書きかけとして残し, 記録した定義で置き換えない
    if (mounting ? dirty : before === null && dirty) {
      if (!mounting) setStartNotice({ text: NOT_OPENED })
      // 問題を選ぶ前の書きかけは, 選んだ問題の物として扱う (その問題に保存できるように)
      if (!mounting) setOwner(after)
      return
    }
    // 画面の定義が属する問題の下書きに残す (前の切り替えがまだ画面に開いていなければ, 前の問題のもの)
    // (聞いている下書きがその問題の画面の下書きなら, 上書きは無し)
    const ownerKey = typeof owner === 'string' ? draftKey({ project: owner, part }) : null
    if (ownerKey !== null && unwritten && draft?.tab !== ownerKey) {
      writeDraft(
        {
          spec: whole,
          fileName,
          ...(typedName && typedName !== fileName ? { saveName: typedName } : {}),
          ownFile,
          ...networkFields(owner as string),
          ...scopeFields({ project: owner as string, part }),
          time: new Date().toISOString(),
        },
        ownerKey,
      )
    }
    const base = JSON.stringify(latest.current)
    let recorded: { path: string; spec: Spec } | null = null
    let failure: string | null = null
    try {
      const list = await queryClient.fetchQuery({
        queryKey: ['problems'],
        queryFn: api.listProblems,
      })
      const entry = list.problems.find((item) => problemIdOf(item.path) === after)
      if (entry?.usable) {
        const found = await api.readProjectModel(entry.path)
        if (found.exists && found.spec) {
          recorded = { path: found.path, spec: found.spec as unknown as Spec }
        }
      }
    } catch (error) {
      if (error instanceof ApiError && error.status === 422) failure = error.message
    }
    // 待つ間にまた替わった場合は, 後の切り替えに任せる. 定義を編集した場合は編集を残して知らせる
    if (seq !== switchSeq.current) return
    if (JSON.stringify(latest.current) !== base) {
      const from = onScreen.current
      setStartNotice({
        text:
          typeof from === 'string' && from !== after
            ? `${NOT_OPENED}画面の定義は問題「${problemName(from)}」で作ったものです。`
            : NOT_OPENED,
      })
      return
    }
    if (mounting && recorded === null && failure === null) return
    setOwner(after)
    setChosenNetwork(null)
    // 聞く対象は替えた先の問題の下書きだけ (最初に開いたときは, 開いた問題の下書きを聞き済み)
    if (!mounting) setDraft(readDraft({ project: after, part }))
    showRecorded(
      recorded?.path ?? null,
      recorded?.spec ?? null,
      recorded
        ? {
            text: `この問題に記録した定義を開きました (${short(recorded.path)})。`,
            title: recorded.path,
          }
        : failure
          ? {
              text: `この問題に記録した定義を開けませんでした。白紙で開きました。${withoutEnd(failure)}。ファイルを確認してから問題を選び直してください。`,
            }
          : null,
    )
  })
  useEffect(() => {
    const before = lastProject.current
    lastProject.current = project
    if (before === project || project === null) return
    void switchProject(before, project)
  }, [project])

  // 2 つ以上のモデルを学ぶ課題で, 選んだモデルの定義を開く. 今の定義に戻れるのは保存した所までなので,
  // 保存していない変更があれば, 消してよいかを先に聞く
  const openNetwork = async (name: string) => {
    if (networks === null || project === null || name === network) return
    if (
      unwritten &&
      !window.confirm(
        `今の定義に、保存していない変更があります。モデル ${name} を開くと、その変更は消えます。開きますか。`,
      )
    ) {
      return
    }
    const seq = ++switchSeq.current
    const base = JSON.stringify(latest.current)
    setOpeningNetwork(true)
    try {
      const found = await api.readProjectModel(networks.problem, name)
      if (seq !== switchSeq.current) return
      if (JSON.stringify(latest.current) !== base) {
        setStartNotice({
          text: `モデル ${name} は開いていません（読み込む間に、今の定義が変わったため）。もう一度選んでください。`,
        })
        return
      }
      setOwner(project)
      setChosenNetwork({ project, name })
      const spec = found.exists && found.spec ? (found.spec as unknown as Spec) : null
      showRecorded(found.path, spec, {
        text: spec
          ? `モデル ${name} の定義を開きました (${short(found.path)})。`
          : `モデル ${name} の定義は、まだありません。学習を始めると、式に合う定義を自動で書きます。その前に直す場合は、ここで組み立てて保存してください。`,
        title: found.path,
      })
    } catch (error) {
      if (seq !== switchSeq.current) return
      setStartNotice({
        text: `モデル ${name} の定義を開けませんでした。${withoutEnd(error instanceof Error ? error.message : String(error))}。`,
      })
    } finally {
      setOpeningNetwork(false)
    }
  }

  // 保存の後に, 画面の定義が属する問題の下書きを全ての画面の分まで消し, 聞いている
  // その問題の下書きの帯も閉じる処理 (保存した定義より古い下書きを次に聞かないため)
  const dropSavedDrafts = () => {
    const scope = ownerScope(onScreen.current)
    clearScopeDrafts(scope)
    if (draft !== null && inScope(draft, scope)) setDraft(null)
  }

  // 新しく置くものは, キャンバスに見えている範囲の真ん中の近くで, 他の
  // ノードと重ならない所
  const center = (size = { width: 200, height: 100 }, near?: { x: number; y: number }) => {
    const box = document.querySelector('.react-flow')?.getBoundingClientRect()
    const point = box
      ? flow.screenToFlowPosition({ x: box.left + box.width / 2, y: box.top + box.height / 2 })
      : { x: 300, y: 120 }
    // 見えている範囲 (キャンバスの座標)
    const topLeft = box ? flow.screenToFlowPosition({ x: box.left, y: box.top }) : undefined
    const bottomRight = box ? flow.screenToFlowPosition({ x: box.right, y: box.bottom }) : undefined
    const bounds =
      topLeft && bottomRight
        ? {
            x: topLeft.x,
            y: topLeft.y,
            width: bottomRight.x - topLeft.x,
            height: bottomRight.y - topLeft.y,
          }
        : undefined
    const rects = flow.getNodes().map((node) => ({
      x: node.position.x,
      y: node.position.y,
      width: node.measured?.width ?? 200,
      height: node.measured?.height ?? 100,
    }))
    // 望む位置が見えている範囲の外なら, 見えている範囲の真ん中
    const visible =
      near &&
      (!bounds ||
        (near.x >= bounds.x &&
          near.y >= bounds.y &&
          near.x + size.width <= bounds.x + bounds.width &&
          near.y + size.height <= bounds.y + bounds.height))
    // 望む位置 (選んでいるものの右や複製の元の近く) が見えている範囲の外なら, その位置に置いて
    // 表示をそこへ動かす (真ん中に飛ばさず, つながりの順に並ぶように)
    if (near && !visible) {
      const spot = freeSpot(rects, near, size)
      window.requestAnimationFrame(
        () =>
          void flow.setCenter(spot.x + size.width / 2, spot.y + size.height / 2, {
            duration: 200,
            zoom: flow.getZoom(),
          }),
      )
      return spot
    }
    const wanted = visible
      ? near
      : { x: Math.round(point.x - size.width / 2), y: Math.round(point.y - size.height / 2) }
    return freeSpot(rects, wanted, size, bounds)
  }

  // どこにも保存していない変更がある場合は, 閉じる前に確認
  useEffect(() => {
    const warn = (event: BeforeUnloadEvent) => {
      if (unwritten) event.preventDefault()
    }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [unwritten])

  // 選んでいるもの (ノード, 入力, 出力) が定義にあるか
  const has = (target: Spec, id: string) =>
    id in target.nodes ||
    id in target.inputs ||
    (id.startsWith('output:') &&
      (id.slice(7) in target.outputs || id.slice(7) in (target.ui?.outputs ?? {})))

  // 無くなったノードは選んでいないものとする (念のため)
  const current = selected === null || has(spec, selected) ? selected : null

  // 元に戻す・やり直すで選んでいるものが無くなる場合は, 選択を外す
  const { undo, redo, previous, next: following } = history
  // 名前の変更を戻す (やり直す) 場合は, 選択も元の (新しい) 名前に移す
  const reselect = useCallback(
    (previousSpec: Spec) => {
      const target = viewOf(previousSpec)
      if (selected === null || has(target, selected)) return
      // ノード, 入力, 出力 (output: を付けた id) の名前を比べる
      const ids = (item: Spec) => [
        ...Object.keys(item.nodes),
        ...Object.keys(item.inputs),
        ...[...Object.keys(item.outputs), ...Object.keys(item.ui?.outputs ?? {})].map(
          (name) => `output:${name}`,
        ),
      ]
      const now = new Set(ids(spec))
      const then = new Set(ids(target))
      const gone = [...then].filter((id) => !now.has(id))
      const added = [...now].filter((id) => !then.has(id))
      if (gone.length === 1 && added.length === 1 && added[0] === selected) {
        setSelected(gone[0]!)
      } else {
        setSelected(null)
      }
    },
    [selected, spec, viewOf],
  )
  const undoSpec = useCallback(() => {
    if (!previous) return
    reselect(previous)
    undo()
  }, [previous, reselect, undo])
  const redoSpec = useCallback(() => {
    if (!following) return
    reselect(following)
    redo()
  }, [following, reselect, redo])

  // 写したノード (部品, 引数, 呼び出しの設定, 説明)
  const [clipboard, setClipboard] = useState<NodeDef | null>(null)

  // ノードのコピーを置いて選ぶ (置き場所は, 見えている範囲の真ん中か元のノードの右下)
  const paste = (source: NodeDef, position: { x: number; y: number }) => {
    if (editingName && makesCycle(spec.subgraphs, editingName, source.unit)) {
      notify(`${source.unit} は sub.${editingName} の中に置けません (互いに使い合うため)。`)
      return
    }
    const pasted = pasteNode(spec, source, position)
    setSpec(pasted.spec)
    setSelected(pasted.name)
    // 貼り付けた部品が見えたままになるよう, 後から入力の側へ戻さない
    setPlaceRequest((count) => count + 1)
  }
  const duplicate = (name: string) => {
    const node = spec.nodes[name]
    if (!node) return
    // 元のノードの近くで, 重ならない所
    const size = unitSize(unitMap.get(node.unit))
    paste(node, center(size, { x: (node.ui?.x ?? 0) + 40, y: (node.ui?.y ?? 0) + 40 }))
  }

  // 写す (Ctrl+C), 貼る (Ctrl+V), 複製する (Ctrl+D). 部品のノードを選んで
  // いる場合だけ (それ以外はブラウザの標準の操作)
  const onClipboardKey = useEffectEvent((key: string): boolean => {
    const node = current !== null ? spec.nodes[current] : undefined
    // 文字を選んでいる場合の Ctrl+C は, その文字のコピー (ブラウザの標準)
    const text = !(window.getSelection()?.isCollapsed ?? true)
    if (key === 'c' && node && !text) setClipboard(node)
    else if (key === 'v' && clipboard)
      paste(clipboard, center(unitSize(unitMap.get(clipboard.unit))))
    else if (key === 'd' && node && current !== null) duplicate(current)
    else return false
    return true
  })

  // 部品はキャンバスの真ん中に置いて選択
  // 部品のノードを選んでいる場合は, その右 (接続先になることが多い) に置く
  // focus: キーボードで置いた場合 (検索欄の Enter) は詳細の最初の欄に移る
  // at: 部品の一覧からキャンバスに落とした位置 (その場所に置き, 線は引かない)
  const add = (
    unit: UnitSpec,
    focus = false,
    at?: { x: number; y: number },
    params?: Record<string, unknown>,
  ) => {
    if (editingName && makesCycle(spec.subgraphs, editingName, unit.name)) {
      notify(`${unit.name} は sub.${editingName} の中に置けません (互いに使い合うため)。`)
      return
    }
    const from = current !== null ? (spec.nodes[current] ?? spec.inputs[current]) : undefined
    const near =
      from?.ui?.x !== undefined && from.ui.y !== undefined
        ? { x: from.ui.x + 280, y: from.ui.y }
        : undefined
    const added = addNode(spec, unit, at ?? center(unitSize(unit), near))
    const name = Object.keys(added.nodes).find((key) => !(key in spec.nodes)) ?? null
    // 部品の一覧で選んだ学習済みの重みの引数の値を書く
    const placed =
      params && name
        ? {
            ...added,
            nodes: {
              ...added.nodes,
              [name]: {
                ...added.nodes[name]!,
                params: { ...added.nodes[name]!.params, ...params },
              },
            },
          }
        : added
    // 選んでいる入力かノードがあれば, つなぎ方が決まる場合はそこから線を引く
    const units = new Map(unitMap).set(unit.name, unit)
    const next =
      !at && from && current !== null && name ? connectFrom(placed, units, current, name) : placed
    setSpec(next)
    setSelected(name)
    // 置いた部品が見えたままになるよう, 後から入力の側へ戻さない
    setPlaceRequest((count) => count + 1)
    // キーボードで続けて操作できるように, 詳細の最初の欄に移る (畳んでいれば開く)
    if (!focus) return
    setPanels((current) => ({ ...current, right: true }))
    // 名前の欄ではなく, 引数の最初の欄 (無ければ入力元) に移る
    window.requestAnimationFrame(() => {
      const panel = 'aside[aria-label="詳細"]'
      ;(
        document.querySelector<HTMLElement>(`${panel} [data-first-field] :is(input, select)`) ??
        document.querySelector<HTMLElement>(`${panel} fieldset :is(select, input)`)
      )?.focus()
    })
  }

  // 2 つ以上のノード (本体と部分モデルの中) が使う部分モデルの名前
  // (1 つのノードだけのものにする操作を出すもの)
  const forkable = new Set(
    Object.keys(whole.subgraphs ?? {}).filter(
      (name) =>
        [whole, ...Object.values(whole.subgraphs ?? {})]
          .flatMap((graph) => Object.values(graph.nodes ?? {}))
          .filter((node) => node.unit === `${SUBGRAPH_PREFIX}${name}`).length > 1,
    ),
  )

  // 元の定義を写した部分モデル (コピーし直せるもの) の部品の名前
  const refreshable = new Set(
    Object.entries(whole.subgraphs ?? {})
      .filter(([, sub]) => subgraphOrigin(sub))
      .map(([name]) => `${SUBGRAPH_PREFIX}${name}`),
  )
  // 部分モデルを, コピーした元の定義の今の中身で置き換える (名前はそのまま)
  const refresh = async (name: string) => {
    const origin = subgraphOrigin(whole.subgraphs?.[name])
    if (!origin) return
    try {
      const model =
        origin.kind === 'model'
          ? await api.getModel(origin.name)
          : await api.getExample(origin.name)
      if (origin.kind === 'model' && origin.name === ownFile) {
        notify(`${origin.name} は今開いている定義なのでコピーし直せません。`)
        return
      }
      // 読み込みの間に定義が変わっても, 今の定義に対して行う
      const outcome = refreshSubgraph(latest.current, name, model.spec as unknown as Spec, origin)
      if (!outcome) notify(`sub.${name} はもう無いのでコピーし直しませんでした。`)
      else if (!outcome.changed) notify(`sub.${name} は ${origin.name} と同じ中身です。`)
      else {
        setHistory(outcome.spec)
        notify(
          `sub.${name} を ${origin.name} の今の中身でコピーし直しました (元に戻すで戻せます)。`,
        )
      }
    } catch (error) {
      notify(
        `sub.${name} をコピーし直せません: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
  }

  // 部分モデルの編集を始める (path が空なら本体に戻る)
  const openPath = (path: string[]) => {
    setEditPath(path)
    setSelected(null)
    const name = path.at(-1)
    if (name && whole.subgraphs?.[name]) {
      // 位置の無いもの (写した例など) は, 編集を始めるときに位置を書く
      // (履歴に残さず, 保存していない変更にもしない)
      const view = subgraphView(whole, name)
      const placed = placeMissing(view, unitsFor(view))
      if (JSON.stringify(placed) !== JSON.stringify(view)) {
        const next = writeSubgraph(whole, name, placed)
        history.replace(next)
        if (!dirty) setSaved(JSON.stringify(next))
        // プロジェクトに書いた定義と同じなら, 書いた定義にも位置を書く (位置だけで下書きに
        // 残さないため)
        if (
          projectSaved !== null &&
          JSON.stringify({ ...whole, name: projectSaved.spec.name }) ===
            JSON.stringify(projectSaved.spec)
        ) {
          setProjectSaved({ ...projectSaved, spec: { ...next, name: projectSaved.spec.name } })
        }
      }
    }
    showReadable()
    window.requestAnimationFrame(() => {
      // 編集を始めたら戻る操作に, 戻ったらキャンバスに
      document
        .querySelector<HTMLElement>(path.length > 0 ? '[data-edit-back]' : '.react-flow')
        ?.focus()
    })
  }

  // 選んでいるノード (無ければキャンバス) に focus を移す
  const focusSelected = useEffectEvent(() => {
    const node =
      current !== null
        ? document.querySelector<HTMLElement>(`.react-flow__node[data-id="${CSS.escape(current)}"]`)
        : null
    ;(node ?? document.getElementById('canvas'))?.focus()
  })
  // Esc は編集している部分モデルから 1 つ上に戻り, / は部品を探す欄に移る
  const onNavKey = useEffectEvent((key: string): boolean => {
    if (key === 'Escape' && validPath.length > 0) {
      openPath(validPath.slice(0, -1))
      return true
    }
    if (key === '/') {
      // 畳んでいる場合は開いてから (開いた後の描画で) 移る
      openAdjust('left')
      setPanels((current) => ({ ...current, left: true }))
      setSearchRequest((count) => count + 1)
      return true
    }
    return false
  })
  // Ctrl (Mac は Cmd) + Z で元に戻し, Shift も押すか Ctrl + Y でやり直す
  // 文字を打つ欄ではブラウザの標準の操作 (文字の取り消し) を使い, 開いた
  // ダイアログの中では定義を戻さない
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      // 部品の外 (ML-Studio の上部のバーなど) で押したキーは扱わない
      if (outsideStage(event.target)) return
      const target = event.target as HTMLElement | null
      // Ctrl+S (Mac は Cmd+S) は文字の欄の中でも保存 (ブラウザのページの保存の
      // 代わり). 欄の打ちかけの値は, 欄を離れて反映してから保存. ダイアログの
      // 中では何もしない
      const modifier = (event.ctrlKey || event.metaKey) && !event.altKey
      if (modifier && event.key.toLowerCase() === 's' && !event.shiftKey) {
        event.preventDefault()
        if (target?.closest('dialog[open]')) return
        // 保存のボタンは「調整する」の中にあり, 一度開けば, たたんでも描いたまま残るので押せる.
        // 一度も開いていなければ, 押す所を ① で案内する
        if (!document.querySelector('[data-save]')) {
          setStartNotice({
            text: '保存するときは、「調整する」を開き、上の「保存」を押します。',
            kind: 'save-hint',
          })
          return
        }
        // 保存の後は, 前にいた所に戻る (focus を失わない)
        const before = document.activeElement instanceof HTMLElement ? document.activeElement : null
        before?.blur()
        window.requestAnimationFrame(() => {
          document.querySelector<HTMLButtonElement>('[data-save]:not(:disabled)')?.click()
          if (before?.isConnected) before.focus()
        })
        return
      }
      if (target?.closest('dialog[open], textarea') || target?.isContentEditable) return
      // 詳細の欄の中の Esc は, 欄を離れて選んでいるノード (無ければキャンバス) に戻る
      // 名前の欄には / を書けないので, / は部品を探す欄に移る (置いた後に続けて探せる)
      if (
        event.key === '/' &&
        !event.ctrlKey &&
        !event.metaKey &&
        target instanceof HTMLInputElement &&
        target.dataset.nameField !== undefined
      ) {
        event.preventDefault()
        onNavKey('/')
        return
      }
      if (
        event.key === 'Escape' &&
        !event.isComposing &&
        event.keyCode !== 229 &&
        target?.closest('aside[aria-label="詳細"]') &&
        (target instanceof HTMLInputElement || target instanceof HTMLSelectElement)
      ) {
        event.preventDefault()
        // 打ちかけの文字は捨てて (Esc は取り消し) から欄を離れる
        if (target instanceof HTMLInputElement && target.type !== 'checkbox') {
          target.value = target.dataset.committed ?? target.defaultValue
        }
        target.blur()
        focusSelected()
        return
      }
      // 他で扱ったキーは扱わない (Esc はキャンバスが選択を外すのにも使うので除く)
      if (event.defaultPrevented && event.key !== 'Escape') return
      // 文字を打つ欄ではブラウザの標準 (文字の取り消し). ただし打ちかけの文字
      // が無い欄 (値を反映した後) の Ctrl+Z とやり直しは定義を戻す (欄の文字
      // だけが戻って定義と食い違わないように)
      const pristine =
        target instanceof HTMLInputElement &&
        target.dataset.committed !== undefined &&
        target.value === target.dataset.committed &&
        (event.ctrlKey || event.metaKey) &&
        ['z', 'y'].includes(event.key.toLowerCase())
      if (
        target instanceof HTMLInputElement &&
        !pristine &&
        !['checkbox', 'radio', 'button', 'submit', 'range', 'color'].includes(target.type)
      ) {
        return
      }
      // 修飾キーの無い Esc (部分モデルを 1 つ上に戻る) と / (部品を探す欄へ)
      if (!event.ctrlKey && !event.metaKey && !event.altKey) {
        if (target instanceof HTMLSelectElement) return
        // 押し続けた場合の繰り返しでは, 階層を続けて戻らない
        if (event.repeat) return
        if ((event.key === 'Escape' || event.key === '/') && onNavKey(event.key)) {
          event.preventDefault()
        }
        return
      }
      if (!(event.ctrlKey || event.metaKey) || event.altKey) return
      const key = event.key.toLowerCase()
      if (key === 'z' && !event.shiftKey) undoSpec()
      else if ((key === 'z' && event.shiftKey) || key === 'y') redoSpec()
      else if (event.shiftKey || !['c', 'v', 'd'].includes(key)) return
      // 押し続けた場合の繰り返しでは, コピーを増やさない
      else if (event.repeat) return
      else if (!onClipboardKey(key)) return
      event.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [undoSpec, redoSpec])

  // 読み込み中と読めないときも段階の名前の見出しを置く (画面に h1 が無い間を作らない).
  // 読めないエラーは画面を開いたときの読み込みのエラーなので読み上げない
  if (units.isPending || units.error) {
    return (
      <div className="p-6">
        <PageHeader title={STAGE_NAME} subtitle={STAGE_SUMMARY} />
        {units.error ? (
          <ErrorBox error={units.error} live={false} />
        ) : (
          <Spinner label="部品の一覧を読み込み中" />
        )}
      </div>
    )
  }

  // 前提が不足の間は, ① に前提が不足の文と戻るボタンだけを出し, ② と ③ は出さない
  const blocked = progress?.state === 'blocked'
  // 問題の設定が完了していないときの, 答える問い (名前は API が ML-Quest から返す値). 戻るボタンは
  // 最初の問いの節を開く (問題の設定の段階のクエリパラメータ `section`)
  const questions = blocked
    ? (progress.missing ?? []).filter((item) => item.title !== null && item.section !== null)
    : []
  const answerPath =
    back === 'problem' && project !== null && questions[0]
      ? `/problems/${encodeURIComponent(project)}?section=${questions[0].section}`
      : undefined
  // 直すところ (定義のエラーと, 形の推定で失敗したノード) があるか
  const hasErrors =
    !isUnstarted(whole) &&
    ((checkData?.issues ?? []).some((issue) => issue.severity === 'error') ||
      failedNodes(checkData, spec).length > 0 ||
      wholeErrors > 0)
  // ① の頭に出す, 残っている決めること (直すところ, ML-Studio の進捗の次の操作, 始め方の案内)
  const remaining =
    blocked || progress?.state === 'skip'
      ? null
      : hasErrors
        ? '下の「直すところ」を直してから、「データセットと学習のプロジェクト」の「この場所に保存」で保存します。'
        : progress?.next && (progress.state === 'none' || progress.state === 'stale')
          ? progress.next.detail
          : progress?.state === 'done'
            ? progress.summary
            : isUnstarted(whole)
              ? '「データセットと学習のプロジェクト」で入力と出力を作るか、「同梱の例から始める」で例を開きます。部品を 1 つずつ並べるときは、下の「調整する」を開きます。'
              : '組み立てたら、「データセットと学習のプロジェクト」の「この場所に保存」で、学習のプロジェクトに保存します。'
  const carriedNote =
    carriedRead?.failure ??
    (carriedRead?.carried && carriedText(carriedRead.carried, whole, unitsFor(whole)))
  const networkNote = networks?.items.find((item) => item.name === network)?.note
  const lead = (
    <>
      {/* 2 つ以上のモデルを学ぶ課題だけ, 直すモデルを選ぶ欄を出す */}
      {networks && !blocked && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px]">
          <label className="flex items-center gap-2">
            <span className="font-semibold">直すモデル</span>
            <select
              ref={networkSelect}
              value={network ?? ''}
              disabled={openingNetwork || saving}
              aria-describedby={networkNote ? networkNoteId : undefined}
              onChange={(event) => void openNetwork(event.target.value)}
              className="h-7 rounded-md border border-line bg-bg px-1 text-[13px]"
            >
              {networks.items.map((item) => (
                <option key={item.name} value={item.name}>
                  {networkLabel(item)}
                </option>
              ))}
            </select>
          </label>
          {networkNote && (
            <span id={networkNoteId} className="text-ink-2">
              {networkNote}
            </span>
          )}
        </div>
      )}
      {/* 前提が不足の間は, 前提が不足の文と戻るボタンだけを出す */}
      {startNotice && !blocked && (
        <p role="status" title={startNotice.title} className="text-[13px] text-ink-2">
          {startNotice.text}
        </p>
      )}
      {/* 引き継いだかと理由は, 段階を開けばいつも見えるように, 前提が不足の間も出す */}
      {carriedNote && (
        <p role="status" aria-label="前の問題からの引き継ぎ" className="text-[13px] text-ink-2">
          {carriedNote}
        </p>
      )}
      {progress?.state === 'skip' && (
        <p role="status" className="text-[15px] text-ink-2">
          {progress.summary}
        </p>
      )}
      {progress?.state === 'blocked' && (
        <section
          aria-label={STATE_NAMES.blocked}
          className="flex flex-wrap items-center gap-3 text-[15px] text-warning-text"
        >
          <span role="status">{progress.summary}</span>
          {questions.length > 1 && (
            <ul aria-label="答える問い" className="w-full list-disc pl-5 text-[13px] text-ink-2">
              {questions.map((item) => (
                <li key={item.id}>
                  「{item.section}. {item.section_title}」の「{item.title}」
                </li>
              ))}
            </ul>
          )}
          {onStageChange && back && (
            <Button
              variant="secondary"
              onClick={() =>
                answerPath !== undefined ? onStageChange(back, answerPath) : onStageChange(back)
              }
            >
              {STAGE_NAMES[back]}の段階へ戻る
            </Button>
          )}
        </section>
      )}
      {mismatch && !blocked && (
        <p role="status" className="flex flex-wrap items-center gap-2 text-[13px]">
          <Badge tone="warn">形の食い違い</Badge>
          <span>{mismatch}</span>
        </p>
      )}
      {baseText && !blocked && (
        <p
          role="status"
          aria-label="問題の設定で選んだモデルと層"
          className="flex flex-wrap items-center gap-2 text-[13px]"
        >
          <Badge tone="warn">選んだ層と違う</Badge>
          <span>{baseText}</span>
        </p>
      )}
      {draft && !blocked && (
        <section
          aria-label="保存していない定義の下書き"
          className="flex flex-wrap items-center gap-2 rounded-md bg-accent-soft px-3 py-1.5 text-xs"
        >
          <span>
            保存していない定義 <span className="font-mono">{draft.saveName ?? draft.fileName}</span>{' '}
            ({formatTime(draft.time)}) の下書きがあります。
          </span>
          <button
            type="button"
            disabled={saving}
            onClick={() => {
              if (
                unwritten &&
                !window.confirm('保存していない今の変更を捨てて、下書きを戻しますか。')
              ) {
                return
              }
              let placed: Spec
              try {
                placed = withStateVersion(placeMissing(draft.spec, unitsFor(draft.spec)))
              } catch {
                clearDraft(draft.tab)
                setDraft(null)
                return
              }
              // 戻した下書きは, この画面のものとして書き直す
              if (draft.tab !== draftKey(screenScope)) clearDraft(draft.tab)
              resetTo(placed)
              setExample(null)
              showReadable()
              setFileName(draft.fileName)
              setTypedName(draft.saveName ?? null)
              setNameEpoch((count) => count + 1)
              setOwnFile(draft.ownFile)
              setChosenNetwork(
                draft.project !== undefined && draft.network !== undefined
                  ? { project: draft.project, name: draft.network }
                  : null,
              )
              // 保存していない変更として戻す
              setSaved('')
              setProjectSaved(null)
              setEditPath([])
              setSelected(null)
              setDraft(null)
            }}
            className="rounded border border-line bg-surface px-2 py-0.5 font-medium hover:bg-surface-2"
          >
            下書きを開く
          </button>
          <button
            type="button"
            disabled={saving}
            onClick={() => {
              // 同じ問題のそれより古い下書きも削除 (次に開いたときに出てこないように)
              clearScopeDrafts(
                { project: draft.project ?? null, part: draft.part ?? null },
                draft.time,
              )
              setDraft(null)
            }}
            className="rounded px-2 py-0.5 text-ink-2 hover:bg-surface-2"
          >
            下書きを捨てる
          </button>
        </section>
      )}
      {remaining && (
        <p className="flex gap-2 text-[15px]">
          <RemainingMark error={hasErrors} />
          <span>{remaining}</span>
        </p>
      )}
    </>
  )
  // ① の直すところとライセンスの行から, ノードか出力を「調整する」の欄で選ぶ. sub が文字列ならその部分モデル, null なら本体,
  // undefined なら今編集している定義 (直すところは, 画面で編集している定義のノードを指すため)
  const pick = (id: string, sub?: string | null) => {
    openAdjust('right')
    if (typeof sub === 'string') openPath([sub])
    // 本体のノード (ライセンスの行) は, 部分モデルの中に同じ名前があっても本体に戻って選ぶ
    else if (sub === null) {
      if (validPath.length > 0) openPath([])
    } else if (validPath.length > 0 && !(id in spec.nodes) && !id.startsWith('output:'))
      openPath([])
    setPanels((current) => ({ ...current, right: true }))
    window.requestAnimationFrame(() => {
      setSelected(id)
      // 選んだ後に描いた詳細の欄を見える所へ送り, 最初の欄 (無ければ欄そのもの) に移る
      window.requestAnimationFrame(() => {
        const panel = document.querySelector<HTMLElement>('aside[aria-label="詳細"]')
        if (!panel) return
        panel.scrollIntoView({ block: 'nearest' })
        ;(panel.querySelector<HTMLElement>('[data-first-field] :is(input, select)') ?? panel).focus(
          { preventScroll: true },
        )
      })
    })
  }

  // ① か保存するダイアログの使っていない入力を, 「調整する」のキャンバスで選ぶ. 次にするのは線をつなぐ
  // ことなので, 詳細の欄は開かず, 重ねて出す幅ではキャンバスを隠さないように畳む
  const pickInput = ({ name, sub }: UnusedInput) => {
    openAdjust()
    if (editingName !== sub) openPath(sub === null ? [] : [sub])
    if (overlayRef.current) setPanels(() => ({ left: false, right: false }))
    setSelected(name)
    showReadable(name)
    window.requestAnimationFrame(() =>
      window.requestAnimationFrame(() => {
        const canvas = document.getElementById('canvas')
        canvas?.scrollIntoView?.({ block: 'nearest' })
        canvas?.focus({ preventScroll: true })
      }),
    )
  }

  return (
    <>
      <div className="h-full overflow-y-auto bg-bg pb-3 text-ink">
        <Toolbar
          blocked={blocked}
          lead={lead}
          adjustTarget={adjustTarget}
          detailTarget={detailTarget}
          licenses={licenses}
          // 開いた定義が変わったか下書きを戻したら, 保存する名前の欄を作り直す
          key={`${fileName}:${nameEpoch}`}
          initialName={typedName ?? undefined}
          requestedDialog={requestedDialog}
          autoRequested={autoRequested}
          onRequestedDialogDone={requestedDialogDone}
          onNameChange={setTypedName}
          onSavingChange={setSaving}
          savedNotice={savedNotice}
          spec={spec}
          units={unitMap}
          whole={whole}
          editing={editingName}
          fileName={fileName}
          dirty={unwritten}
          inProject={dirty && !unwritten && projectSaved !== null}
          check={paneCheck}
          checking={check.isFetching || debounced !== target}
          onChange={setSpec}
          onLoad={(name, loaded, source) => {
            clearDraft(draftKey(screenScope))
            setDraft(null)
            setProjectSaved(null)
            setTypedName(null)
            setNameEpoch((count) => count + 1)
            // 前の定義の部分モデルの通知は消す. 実験のコピーは, 保存の仕方を知らせる
            setNotice(null)
            setStartNotice(
              source === 'experiment'
                ? {
                    text: `実験の定義のコピーを開きました。「データセットと学習のプロジェクト」の「学習のプロジェクトに保存」で、models/ の下の名前（例: ${name}）を付けて保存できます。`,
                  }
                : null,
            )
            setOwnFile(source === 'model' ? name : null)
            // 位置の無いもの (手で書いた定義など) は, 開いたときに一度だけ
            // 段に分けた位置を書く (後の編集で動かないように)
            const placed = withStateVersion(placeMissing(loaded, unitsFor(loaded)))
            resetTo(placed)
            setExample(source === 'example' ? { spec: placed, filled: false } : null)
            setEditing(null)
            setSaved(JSON.stringify(placed))
            // 開いた定義を, 層の名前が読める倍率で見せる
            showReadable()
            setFileName(name)
            setSelected(null)
          }}
          ownFile={ownFile}
          onDeletedOwn={() => {
            setOwnFile(null)
            setSaved('')
          }}
          onSaved={(name, savedSpec) => {
            dropSavedDrafts()
            // 保存の間に打ち直した名前は残す
            setTypedName((typed) => (typed === name ? null : typed))
            const errorCount = (check.data?.issues ?? []).filter(
              (issue) => issue.severity === 'error',
            ).length
            setSavedNotice(
              errorCount > 0
                ? {
                    text: `${name} に保存しました。エラーが ${errorCount} 件残っています。`,
                    warn: true,
                  }
                : { text: `${name} に保存しました。` },
            )
            window.setTimeout(() => setSavedNotice(null), 3000)
            setOwnFile(name)
            // 保存した定義の名前を今の定義にも反映 (保存の間の編集は残す)
            history.replace((current) => ({ ...current, name: savedSpec.name }))
            setFileName(name)
            setSaved(JSON.stringify(savedSpec))
          }}
          center={center}
          onSelect={setSelected}
          onArrange={() => {
            setSpec((current) => arrangeSpec(current, unitsFor(current)))
            // 並べ直した全体が見えるように表示の範囲を合わせる
            // (大きなモデルでは 0.2 倍まで小さくする)
            window.requestAnimationFrame(
              () => void flow.fitView({ duration: 200, maxZoom: 1, minZoom: 0.2, padding: 0.1 }),
            )
          }}
          onUndo={previous ? undoSpec : undefined}
          onRedo={following ? redoSpec : undefined}
          onDataset={(info, template) => {
            // 本体の定義に 1 回の変更として入れ, 部品の一覧の上にも知らせる
            const current = latest.current
            // 読む間 (テンプレートを書き換える間) に定義が変わっていれば入れない (変えた定義を, 読む前の
            // 定義から作った結果で戻さないため)
            if (!sameDefinition(template.base, current)) {
              const lines = [
                '入力と出力を作る間に定義が変わったので、何も変えていません。もう一度「入力と出力を作る」を押してください。',
              ]
              notify(lines[0]!)
              return { lines, applied: false }
            }
            const adapted = template.applied
              ? { ...template.applied, spec: { ...template.applied.spec, name: current.name } }
              : null
            const applied = applyDatasetInputs(
              current,
              info,
              unitsFor(current),
              adapted,
              template.argNames,
              template.inferred,
              opened,
            )
            if (info.base) setExample((value) => value && { ...value, filled: true })
            setHistory(applied.spec)
            setBaseline(withStateVersion(applied.spec))
            // 入れ直した定義も, 層の名前が読める倍率で入力の側から見せる
            showReadable()
            const lines = [
              datasetSummary(info, taskNames, entryNames, kindNames),
              ...applied.notes,
              ...template.notes,
            ]
            // 選んだモデルと層との違いは, ダイアログの中にはいつも出している. 閉じた後の画面では,
            // 問題を選んでいない間は通知の帯が無いので, ここに足す
            const difference =
              project === null
                ? baseDifference(applied.spec, info, unitsFor(applied.spec), opened)
                : null
            notify([...lines, ...(difference ? [difference.text] : [])].join('. '))
            return { lines, applied: true, backTo: applied.backTo }
          }}
          network={network}
          foreign={
            typeof screenOwner === 'string' && project !== null && screenOwner !== project
              ? { from: problemName(screenOwner), to: problemName(project) }
              : null
          }
          onForeignAccept={() => {
            if (project !== null) setOwner(project)
          }}
          onProjectSaved={(path, savedSpec) => {
            // 書いた定義と同じ間は下書きに残さない. 画面の定義が属する問題の下書きは削除
            setProjectSaved({ spec: savedSpec, project: ownerScope(onScreen.current).project })
            dropSavedDrafts()
            setSavedNotice({ text: `${short(path)} に保存しました。`, title: path })
            window.setTimeout(() => setSavedNotice(null), 3000)
          }}
          opened={opened}
          onTemplate={(loaded, base, source) => {
            // 読み込みの間に定義が変わっていれば開かない (作った入力と出力や, 変えた定義を
            // テンプレートで消さないため)
            if (!sameDefinition(base, latest.current)) return false
            // 保存する名前はそのまま (開いているデータセットとプロジェクトの
            // ダイアログを閉じずに, 続けて入力と出力を作って保存できるように).
            // 開いた通知はダイアログの中に出す. 前の定義の通知は消す
            setNotice(null)
            setStartNotice(null)
            setOwnFile(null)
            setProjectSaved(null)
            // ML-Studio で問題を選んでいれば, テンプレートをおすすめの形として示すため部品の一覧を
            // 畳む (左上のボタンか / で 1 回で開ける)
            if (project !== null) setPanels((current) => ({ ...current, left: false }))
            const placed = withStateVersion(placeMissing(loaded, unitsFor(loaded)))
            resetTo(placed)
            // 前の問題から引き継いだ定義は, 使う人が選んだモデルなので値を入れない
            setExample(source === 'example' ? { spec: placed, filled: false } : null)
            setEditing(null)
            // まだどこにも保存していないので, 保存していない変更にする (閉じる
            // ときに確かめ, 下書きにも残す)
            setSaved('')
            showReadable()
            setSelected(null)
            return true
          }}
          onFix={(id) => {
            if (id === null) openAdjust()
            else pick(id)
          }}
          unused={unused}
          onPickInput={pickInput}
        >
          <DecideIssues spec={spec} check={checkData} licenses={licenses} onPick={pick} />
        </Toolbar>
        {!blocked && (
          <div
            className="space-y-3 px-3 pt-3"
            // ② を見出しのボタンで開くときに, Ctrl+S の案内を消す (Fold は ML-Studio と共通の部品
            // なので, 包む要素で押したことを受ける. 直すところや / で開くときは openAdjust で消す)
            onClickCapture={(event) => {
              // ② は, この要素の最初の section (③ はその後ろ) という前提で見分ける
              const heading = event.currentTarget.querySelector(
                ':scope > section:first-child > h2 > button',
              )
              if (
                heading?.getAttribute('aria-expanded') === 'false' &&
                heading.contains(event.target as Node)
              ) {
                // 見出しで開くときは, 前に開こうとした欄を使わない (最初の測りが幅 0 で残った場合)
                requestedPanelRef.current = null
                dropSaveHint()
              }
            }}
          >
            <Fold
              title="調整する"
              summary={adjustSummary(baseline, whole)}
              key={adjustKey}
              defaultOpen={adjustKey > 0}
            >
              {/* キーボードで, 上の操作と部品の一覧を飛ばしてキャンバスへ移る */}
              <a
                href="#canvas"
                className="sr-only rounded-md border border-accent bg-surface text-sm focus:not-sr-only focus:mb-2 focus:inline-block focus:px-3 focus:py-2"
              >
                キャンバスへ移る
              </a>
              <div ref={setAdjustTarget} />
              <div
                ref={setPanesElement}
                data-overlay={overlay ? '' : undefined}
                className="relative grid h-[min(75vh,760px)] min-h-[420px] overflow-hidden rounded-md border border-line"
                style={{
                  // 畳んだ欄 (hidden) と重ねて出す欄は格子に並ばないので, その列も作らない
                  gridTemplateColumns: [
                    panels.left && !overlay ? '16rem' : null,
                    'minmax(0,1fr)',
                    panels.right && !overlay ? '20rem' : null,
                  ]
                    .filter(Boolean)
                    .join(' '),
                }}
              >
                <aside
                  aria-label="部品の一覧"
                  hidden={!panels.left}
                  className={
                    overlay
                      ? `${OVERLAY_PANEL} left-0 w-[min(16rem,calc(100%-3rem))] border-r`
                      : 'min-h-0 border-r border-line bg-surface'
                  }
                >
                  <Palette
                    units={paletteUnits}
                    notice={notice}
                    onAdd={add}
                    onAddWith={(unit, params) => add(unit, false, undefined, params)}
                    onImport={() => setImporting(true)}
                    refreshable={refreshable}
                    onRefresh={(unit) => void refresh(unit.name.slice(SUBGRAPH_PREFIX.length))}
                    onRemove={(unit) => {
                      // 使っているノードがある部分モデルは消さない
                      const name = unit.name.slice(SUBGRAPH_PREFIX.length)
                      const users = subgraphUsers(whole, name)
                      if (users.nodes.length > 0) {
                        notify(
                          `部分モデル sub.${name} はノード ${users.nodes.join('、')} で使っているので消せません。先にそのノードを消してください。`,
                        )
                        return
                      }
                      if (users.subgraphs.length > 0) {
                        notify(
                          `部分モデル sub.${name} は部分モデル ${users.subgraphs.map((item) => `sub.${item}`).join('、')} の中で使っているので消せません。先にそちらを消してください。`,
                        )
                        return
                      }
                      setHistory(removeSubgraph(whole, name))
                      notify(`部分モデル sub.${name} を消しました。`)
                    }}
                  />
                </aside>
                <main id="canvas" tabIndex={-1} className="relative min-h-0 outline-none">
                  {/* 左右の欄を畳む (狭い画面でキャンバスを広く使う) */}
                  <button
                    type="button"
                    onClick={() => setPanels((current) => ({ ...current, left: !current.left }))}
                    aria-expanded={panels.left}
                    aria-label={panels.left ? '部品の一覧を畳む' : '部品の一覧を開く'}
                    title={panels.left ? '部品の一覧を畳む' : '部品の一覧を開く'}
                    className="absolute top-2 left-2 z-10 flex size-7 items-center justify-center rounded-md border border-line bg-surface text-ink-2 shadow-sm hover:bg-surface-2"
                  >
                    {panels.left ? (
                      <PanelLeftClose className="size-4" aria-hidden />
                    ) : (
                      <PanelLeftOpen className="size-4" aria-hidden />
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => setPanels((current) => ({ ...current, right: !current.right }))}
                    aria-expanded={panels.right}
                    aria-label={panels.right ? '詳細を畳む' : '詳細を開く'}
                    title={panels.right ? '詳細を畳む' : '詳細を開く'}
                    className="absolute top-2 right-2 z-10 flex size-7 items-center justify-center rounded-md border border-line bg-surface text-ink-2 shadow-sm hover:bg-surface-2"
                  >
                    {panels.right ? (
                      <PanelRightClose className="size-4" aria-hidden />
                    ) : (
                      <PanelRightOpen className="size-4" aria-hidden />
                    )}
                  </button>
                  {editingName && (
                    <aside
                      aria-label="編集している部分モデル"
                      className="absolute top-2 left-1/2 z-10 flex max-w-[calc(100%-1rem)] -translate-x-1/2 flex-wrap items-center gap-x-2 gap-y-1 rounded-lg border border-accent bg-surface px-3 py-1.5 text-xs shadow-sm"
                    >
                      <nav
                        aria-label="部分モデルの階層"
                        className="flex flex-wrap items-center gap-1"
                      >
                        <button
                          type="button"
                          data-edit-back
                          onClick={() => openPath([])}
                          className="rounded px-1 whitespace-nowrap text-accent-text hover:bg-surface-2"
                        >
                          本体
                        </button>
                        {validPath.map((name, index) => (
                          <span key={name} className="flex items-center gap-1">
                            <span aria-hidden className="text-ink-3">
                              ›
                            </span>
                            {index === validPath.length - 1 ? (
                              <span aria-current="page" className="font-mono">
                                sub.{name}
                              </span>
                            ) : (
                              <button
                                type="button"
                                onClick={() => openPath(validPath.slice(0, index + 1))}
                                className="rounded px-1 font-mono whitespace-nowrap text-accent-text hover:bg-surface-2"
                              >
                                sub.{name}
                              </button>
                            )}
                          </span>
                        ))}
                      </nav>
                      <span
                        className="text-ink-3"
                        title="変更はこの定義の中の部分モデルに入り、それを使う全てのノードに反映されます。"
                      >
                        を編集中 (変更は使っているノード{' '}
                        {subgraphUsers(whole, editingName).nodes.length} 個すべてに反映)
                      </span>
                      {usage && Object.keys(usage.shapes).length > 0 && (
                        <span
                          className="text-ink-3"
                          title="形の推定は本体でこの部分モデルを使う最初のノードに入る形で行います (保存する入力の形は変えません)。"
                        >
                          形はノード {usage.node} に入る形で推定
                        </span>
                      )}
                      {wholeErrors > 0 && (
                        <span className="text-critical-text">本体にエラー {wholeErrors} 件</span>
                      )}
                      <span role="status" className="sr-only">
                        sub.{editingName} を編集中
                      </span>
                    </aside>
                  )}
                  <Canvas
                    onDropUnit={(name, position) => {
                      const unit = unitMap.get(name)
                      if (unit?.available) add(unit, false, position)
                    }}
                    onOpenSubgraph={(name) => openPath([...validPath, name])}
                    spec={spec}
                    units={unitMap}
                    check={checkData}
                    selected={current}
                    onChange={setSpec}
                    onSelect={setSelected}
                    fitRequest={fitRequest}
                    fitAround={fitAround}
                    placeRequest={placeRequest}
                  />
                </main>
                <aside
                  aria-label="詳細"
                  hidden={!panels.right}
                  tabIndex={-1}
                  className={
                    overlay
                      ? `${OVERLAY_PANEL} right-0 w-[min(20rem,calc(100%-3rem))] overflow-y-auto border-l outline-none`
                      : 'min-h-0 relative overflow-y-auto border-l border-line bg-surface outline-none'
                  }
                >
                  {check.error && (
                    <div className="p-3">
                      <ErrorBox error={check.error} live={false} />
                    </div>
                  )}
                  <Inspector
                    spec={spec}
                    units={unitMap}
                    check={paneCheck}
                    selected={current}
                    onChange={setSpec}
                    onSelect={setSelected}
                    onDuplicate={duplicate}
                    onEditSubgraph={(name) => openPath([...validPath, name])}
                    forkable={forkable}
                    onReadWeights={() => api.weights(latest.current)}
                    onForkSubgraph={(node) => {
                      const forked = forkSubgraph(whole, node, editingName)
                      if (!forked) return
                      setHistory(forked.spec)
                      notify(
                        `ノード ${node} は sub.${forked.name} (コピーしたもの) を使うようにしました。中身を変えても他のノードは変わりません。`,
                      )
                    }}
                  />
                </aside>
              </div>
            </Fold>
            <Fold title="詳しく見る">
              <div ref={setDetailTarget} />
            </Fold>
          </div>
        )}
      </div>
      {importing && (
        <SubgraphDialog
          current={ownFile}
          onImport={(name, source, origin) => {
            // 写すと同じ中身のものは 1 つにまとまるので, 変わらない場合は
            // 履歴に残さずに知らせるだけ
            // (部分モデルを編集している間も, 定義全体に写す)
            const embedded = embedSubgraph(whole, name, source, { origin })
            const unit = `${SUBGRAPH_PREFIX}${embedded.name}`
            if (
              whole.subgraphs?.[embedded.name] &&
              JSON.stringify(embedded.spec) === JSON.stringify(whole)
            ) {
              notify(`${unit} は既にあります (同じ中身)。`)
              return
            }
            setHistory(embedded.spec)
            notify(
              embedded.name === name
                ? `${unit} を部品の一覧に足しました。`
                : `${unit} として足しました (同じ名前で中身の違うものがあるか、名前に使えないため)。`,
            )
          }}
          onClose={() => setImporting(false)}
        />
      )}
    </>
  )
}
