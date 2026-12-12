import { useReactFlow, useStoreApi } from '@xyflow/react'
import { useCallback } from 'react'

/**
 * 開いたときのキャンバスの倍率. ノードの一番小さい文字 (形やポートの名前の 10px) が
 * 12px 以上になる大きさ. 全体が入らないモデルでもこの倍率で開き, 残りはドラッグと
 * 拡大縮小で見る (全体に合わせて小さくすると, 層の名前が読めないため)
 */
export const READABLE_ZOOM = 1.2

// ノードの幅の見積もり (まだ測っていないノード)
const NODE_WIDTH = 220

/** 位置と, 測った幅 (あれば) を持つノード */
export interface PlacedNode {
  id: string
  position: { x: number; y: number }
  measured?: { width?: number }
}

/**
 * 読める倍率で開いたときに見せるノード. 全体が幅に入るなら undefined (全体を見せる).
 * 入らないなら, 一番左 (入力の側) から幅に収まるノードだけを返す. データは左から
 * 右へ流れるので, 入力から読み始められるようにするため
 */
export function startNodes(nodes: PlacedNode[], width: number): string[] | undefined {
  if (nodes.length === 0 || width <= 0) return undefined
  const widthOf = (node: PlacedNode) => node.measured?.width ?? NODE_WIDTH
  const left = Math.min(...nodes.map((node) => node.position.x))
  const right = Math.max(...nodes.map((node) => node.position.x + widthOf(node)))
  const visible = width / READABLE_ZOOM
  if (right - left <= visible) return undefined
  // 右端まで幅に入るノード (一番左のノードは必ず入れる)
  const shown = nodes.filter(
    (node) => node.position.x === left || node.position.x + widthOf(node) - left <= visible,
  )
  return shown.map((node) => node.id)
}

/**
 * キャンバスを読める倍率で開く関数を返す. 全体が入れば全体を真ん中に, 入らなければ
 * 入力の側を見せる. まだ測っていないノードがあれば, 測った後に合わせる (React Flow の
 * fitView の待ち合わせ)
 */
export function useReadableView() {
  const flow = useReactFlow()
  const store = useStoreApi()
  return useCallback(() => {
    const ids = startNodes(flow.getNodes(), store.getState().width)
    void flow.fitView({
      duration: 200,
      minZoom: READABLE_ZOOM,
      maxZoom: READABLE_ZOOM,
      padding: 0.1,
      nodes: ids?.map((id) => ({ id })),
    })
  }, [flow, store])
}
