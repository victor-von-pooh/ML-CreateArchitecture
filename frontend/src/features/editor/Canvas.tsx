import {
  Background,
  Controls,
  MiniMap,
  ReactFlow,
  useNodesInitialized,
  useReactFlow,
  useStore,
  useStoreApi,
  type Connection,
  type Edge,
  type EdgeChange,
  type NodeChange,
} from '@xyflow/react'
import { useEffect, useEffectEvent, useMemo, useRef, useState } from 'react'

import type { CheckResult } from '../../api/client'
import { flowEdges, flowNodes, moveItem, UNIT_DRAG_TYPE } from '../../lib/flow'
import { useTheme } from '../../lib/themeContext'
import {
  connect,
  disconnect,
  parseRef,
  removeItem,
  SUBGRAPH_PREFIX,
  type Spec,
  type UnitSpec,
} from '../../lib/graph'
import { outsideStage } from '../../lib/stage'
import {
  checkEachFrame,
  frameShown,
  readyToFit,
  useReadableView,
  type Size,
} from '../../lib/viewport'
import { InputNode, OutputNode, UnitNode } from './nodes'

// キャンバスのノードの種類と表示
const nodeTypes = { unit: UnitNode, modelInput: InputNode, modelOutput: OutputNode }

// 左下のボタンで全体に合わせるときの設定 (小さなモデルを大きくしすぎない. 描くたびに作らない定数)
const WHOLE_FIT = { maxZoom: 1, padding: 0.1 }

// 左下のボタンの名前 (読み上げとマウスを重ねたときの文)
const ARIA_LABELS = {
  'controls.zoomIn.ariaLabel': '拡大',
  'controls.zoomOut.ariaLabel': '縮小',
  'controls.fitView.ariaLabel': '全体に合わせる',
}

/** モデルの定義を編集するキャンバス */
export function Canvas({
  spec,
  units,
  check,
  selected,
  onChange,
  onSelect,
  onOpenSubgraph,
  onDropUnit,
  fitRequest,
  fitAround = null,
  placeRequest = 0,
}: {
  spec: Spec
  units: Map<string, UnitSpec>
  check: CheckResult | undefined
  selected: string | null
  /**
   * 定義の変更 (merge に同じ目印の続けての変更は, 元に戻すで 1 回分). 同じ処理の
   * 中で続けて呼ばれる場合 (線とノードを一緒に消すなど) のために, 今の定義から
   * 新しい定義を作る関数も受け取る
   */
  onChange: (spec: Spec | ((current: Spec) => Spec), merge?: string) => void
  onSelect: (id: string | null) => void
  /** 部分モデルのノードをダブルクリックして, 中身の編集を始める */
  onOpenSubgraph?: (name: string) => void
  /** 部品の一覧から落とした部品を, キャンバスの座標の位置に置く */
  onDropUnit?: (unit: string, position: { x: number; y: number }) => void
  /**
   * 層の名前が読める倍率で入力の側から見せる頼みの回数 (定義を開くたびに 1 増やす). 新しい
   * ノードを描いて大きさを測ってから合わせる. ② がたたまれている間は合わせず, 開いたときに合わせる
   */
  fitRequest: number
  /** 入力の側の代わりに, 周りを見せるノードの名前 (使っていない入力を選んだとき) */
  fitAround?: string | null
  /**
   * 部品を置いた回数 (押して置くとき, ドラッグで置くとき, 貼り付けと複製で 1 増やす). 増えたら,
   * 読める倍率に合わせる頼みを取り下げる (置いた部品が見えたままになるように)
   */
  placeRequest?: number
}) {
  // 計測したノードの大きさ (線の位置の計算に使うので, 作り直しても保持)
  const flow = useReactFlow()
  const readableView = useReadableView()
  const showReadable = useEffectEvent((animate: boolean) => readableView(animate, fitAround))
  const [sizes, setSizes] = useState<Record<string, { width: number; height: number }>>({})
  const nodes = useMemo(
    () =>
      flowNodes(spec, units, check, selected).map((node) =>
        sizes[node.id] ? { ...node, measured: sizes[node.id] } : node,
      ),
    [spec, units, check, selected, sizes],
  )
  // 選んだ線 (Delete で消せるように, 定義とは別に保持)
  const [selectedEdge, setSelectedEdge] = useState<string | null>(null)
  // ノードを選んだら (貼り付けなど), 線の選択は外れたものとする (続けての
  // Delete で線まで消さないため)
  const activeEdge = selected === null ? selectedEdge : null
  const edges = useMemo(() => flowEdges(spec, units, activeEdge), [spec, units, activeEdge])
  const { theme } = useTheme()

  // 読める倍率に合わせる頼みのうち, 合わせ終えたか取り下げたもの (null は最初に描いたときの分がまだ)
  const store = useStoreApi()
  const fitted = useRef<number | null>(null)
  // 測り終える前に時間の上限で合わせた頼み (測り終えたら一度だけ合わせ直す. ユーザーが表示を
  // 動かしたら取り下げる)
  const provisional = useRef<number | null>(null)
  // キャンバスの枠 (ReactFlow の外側の要素) と, その大きさ (② がたたまれている間は 0). React Flow は
  // 隠れている間の枠の大きさを更新しないので, 自分で測る
  const [frameElement, setFrameElement] = useState<HTMLDivElement | null>(null)
  const [frame, setFrame] = useState<Size | undefined>(undefined)
  const observable = typeof ResizeObserver !== 'undefined'
  useEffect(() => {
    if (!frameElement || !observable) return
    const observer = new ResizeObserver(() => {
      const box = frameElement.getBoundingClientRect()
      setFrame({ width: box.width, height: box.height })
    })
    observer.observe(frameElement)
    return () => observer.disconnect()
  }, [frameElement, observable])
  // 測り終えたときと, React Flow が枠の大きさを更新したときに, 下で確認し直すための値
  const initialized = useNodesInitialized()
  const storeSize = useStore((state) => `${state.width}x${state.height}`)
  useEffect(() => {
    // 上限で合わせた後で, まだ合わせ直していない頼みは, 続きの確認だけをする
    const late = fitted.current === fitRequest
    if (late && provisional.current !== fitRequest) return
    if (!frameShown(frame, observable)) return
    // React Flow が今のノードを持ち, 全て測ってあるかは, 描いた時点の値でなくストアで確認する
    // (定義を開いた直後の描画では, React Flow はまだ前のノードを持っている)
    const ids = nodes.map((node) => node.id)
    if (!late) {
      const { nodeLookup, width, height } = store.getState()
      if (!readyToFit(ids, nodeLookup, width, height)) return
    }
    // 次の描画の前に, 今の DOM のノードの大きさが測った大きさと同じかも確認する (前の定義と同じ
    // 名前のノードは, 前に測った大きさが残っているため)
    // 違えば, 次の描画でもう一度確認する (React Flow が測り直しても, ここに来るきっかけが無い
    // ことがあるため). 2 秒たっても測り終えなければ今の大きさで合わせ, 後で測り終えたら, ユーザーが
    // 表示を動かしていなければ一度だけ合わせ直す (負荷が高い PC で, 小さい大きさのまま合わせないため)
    const request = fitRequest
    return checkEachFrame(
      (afterLimit) => {
        if (afterLimit ? provisional.current !== request : fitted.current === request)
          return 'cancel'
        const state = store.getState()
        const root = state.domNode
        const domSize =
          root && observable
            ? (id: string) => {
                const element = root.querySelector<HTMLElement>(
                  `.react-flow__node[data-id="${CSS.escape(id)}"]`,
                )
                return element
                  ? { width: element.offsetWidth, height: element.offsetHeight }
                  : undefined
              }
            : undefined
        return readyToFit(ids, state.nodeLookup, state.width, state.height, domSize)
          ? 'ready'
          : 'wait'
      },
      (timedOut) => {
        // 最初に描いたときは動かさない (動いている間に部品を置くと, 見えている範囲の外に置くため)
        showReadable(fitted.current !== null)
        fitted.current = request
        // 上限で合わせたときだけ, 測り終えた後の合わせ直しを待つ
        provisional.current = timedOut ? request : null
      },
      {
        late,
        refit: () => {
          provisional.current = null
          showReadable(false)
        },
      },
    )
  }, [fitRequest, nodes, initialized, storeSize, frame, observable, store])
  // 合わせる前にユーザーが表示を動かすか, ノードをドラッグするか, 部品を置くか, 全体に合わせたら,
  // 頼みを取り下げる (後から急に表示が飛ばないように)
  const dropFitRequest = () => {
    fitted.current = fitRequest
    provisional.current = null
  }
  // 部品の一覧で押して置いたときと, 貼り付けと複製のときも取り下げる (キャンバスの外の操作なので, 回数の変化で知る)
  const placed = useRef(placeRequest)
  useEffect(() => {
    if (placed.current === placeRequest) return
    placed.current = placeRequest
    fitted.current = fitRequest
    provisional.current = null
  }, [placeRequest, fitRequest])

  // Delete キーで消すと, キャンバスは線とノードの削除を別々に知らせるので,
  // 同じ操作の中の削除を元に戻す 1 回分にまとめる目印
  const deleting = useRef<string | null>(null)
  const deleteMark = () => {
    if (deleting.current === null) {
      deleting.current = `delete:${Date.now()}`
      window.setTimeout(() => {
        deleting.current = null
      }, 0)
    }
    return deleting.current
  }

  // ノードの移動, 選択, 削除を定義に反映
  const onNodesChange = (changes: NodeChange[]) => {
    let next = spec
    const measured: Record<string, { width: number; height: number }> = {}
    const moved: string[] = []
    for (const change of changes) {
      if (change.type === 'dimensions' && change.dimensions) {
        measured[change.id] = change.dimensions
      } else if (change.type === 'position' && change.position) {
        next = moveItem(next, change.id, change.position)
        moved.push(change.id)
      } else if (change.type === 'select' && change.selected) {
        onSelect(change.id)
      } else if (change.type === 'remove') {
        if (selected === change.id) onSelect(null)
      }
    }
    if (Object.keys(measured).length > 0) setSizes((current) => ({ ...current, ...measured }))
    // 同じノードのドラッグの移動は 1 回分にまとめる
    // 消すのは今の定義から (同じ処理の中で先に線を消した結果を上書きしない)
    const removedIds = changes.flatMap((change) => (change.type === 'remove' ? [change.id] : []))
    if (removedIds.length > 0) {
      onChange(
        (current) => removedIds.reduce((value, id) => removeItem(value, units, id), current),
        deleteMark(),
      )
      // 消した後は focus をキャンバスに置く (ページの先頭に戻らないように)
      window.requestAnimationFrame(() => document.getElementById('canvas')?.focus())
    }
    if (next !== spec) onChange(next, moved.length > 0 ? `move:${moved.join(',')}` : undefined)
  }

  // 線の削除を定義に反映
  const onEdgesChange = (changes: EdgeChange[]) => {
    for (const change of changes) {
      if (change.type === 'select') {
        setSelectedEdge(change.selected ? change.id : null)
        if (change.selected) onSelect(null)
      }
    }
    const removedIds = changes.flatMap((change) => (change.type === 'remove' ? [change.id] : []))
    if (removedIds.length > 0) {
      onChange(
        (current) => removedIds.reduce((value, id) => disconnect(value, units, id), current),
        deleteMark(),
      )
    }
  }

  // 線を引いたら, 入力元を定義に追加
  const onConnect = (connection: Connection) => {
    if (!connection.sourceHandle || !connection.targetHandle) return
    onChange(
      connect(spec, units, {
        source: connection.source,
        sourcePort: connection.sourceHandle.replace(/^out:/, ''),
        target: connection.target,
        targetPort: connection.targetHandle.replace(/^in:/, ''),
      }),
    )
  }

  // 自分自身へのつなぎ方は不可
  const isValidConnection = (connection: Connection | Edge) =>
    connection.source !== connection.target &&
    parseRef(connection.source).name !== connection.target

  return (
    <ReactFlow
      ref={setFrameElement}
      onMoveStart={(event) => {
        // 自分で合わせたとき (event が無い) は取り下げない
        if (event) dropFitRequest()
      }}
      onNodeDragStart={dropFitRequest}
      // 部品の一覧からのドラッグを受け付け, 落とした位置に置く
      onDragOver={(event) => {
        if (event.dataTransfer.types.includes(UNIT_DRAG_TYPE)) {
          event.preventDefault()
          event.dataTransfer.dropEffect = 'copy'
        }
      }}
      onDrop={(event) => {
        const unit = event.dataTransfer.getData(UNIT_DRAG_TYPE)
        if (!unit || !onDropUnit) return
        event.preventDefault()
        // 置いた部品が見えたままになるよう, 保留の頼みは取り下げる (後から入力の側へ戻さない)
        dropFitRequest()
        const point = flow.screenToFlowPosition({ x: event.clientX, y: event.clientY })
        onDropUnit(unit, { x: Math.round(point.x - 100), y: Math.round(point.y - 30) })
      }}
      nodes={nodes}
      edges={edges}
      nodeTypes={nodeTypes}
      onNodesChange={onNodesChange}
      onNodeDoubleClick={(_, node) => {
        const unit = spec.nodes[node.id]?.unit
        if (unit?.startsWith(SUBGRAPH_PREFIX)) onOpenSubgraph?.(unit.slice(SUBGRAPH_PREFIX.length))
      }}
      onEdgesChange={onEdgesChange}
      onConnect={onConnect}
      isValidConnection={isValidConnection}
      onPaneClick={() => {
        onSelect(null)
        setSelectedEdge(null)
      }}
      deleteKeyCode={['Backspace', 'Delete']}
      // React Flow は Delete を document で聞くので, focus が部品の範囲の外 (ML-Studio の上部のバーなど)
      // にあるときは消さない
      onBeforeDelete={() => Promise.resolve(!outsideStage(document.activeElement))}
      // 長いモデルの全体も見られるように, 小さくする限度を下げる
      minZoom={0.2}
      colorMode={theme}
      proOptions={{ hideAttribution: true }}
      aria-label="モデルのキャンバス"
      ariaLabelConfig={ARIA_LABELS}
    >
      <Background gap={20} />
      <Controls
        showInteractive={false}
        fitViewOptions={WHOLE_FIT}
        // 左下のボタンで全体に合わせたら, 保留の頼みは取り下げる (後から読める倍率に戻さない)
        onFitView={dropFitRequest}
      />
      {/* 狭い画面ではノードを隠すので出さない */}
      <MiniMap pannable zoomable className="max-2xl:!hidden" />
    </ReactFlow>
  )
}
