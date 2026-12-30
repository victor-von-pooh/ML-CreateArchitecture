import { useReactFlow, useStoreApi } from '@xyflow/react'
import { useCallback } from 'react'

/**
 * 開いたときのキャンバスの倍率. ノードの一番小さい文字 (形やポートの名前の 10px) が
 * 12px 以上になる大きさ. 全体が入らないモデルでもこの倍率で開き, 残りはドラッグと
 * 拡大縮小で見る (全体に合わせて小さくすると, 層の名前が読めないため)
 */
export const READABLE_ZOOM = 1.2

/** 表示の範囲を合わせるときの余白 (React Flow の fitView の padding. 枠に対する割合) */
export const READABLE_PADDING = 0.1

// まだ測っていないノードの大きさの見積もり (実際より広めにして, 端が欠けないように)
const NODE_WIDTH = 260
const NODE_HEIGHT = 120

/** 位置と, 測った大きさ (あれば) を持つノード */
export interface PlacedNode {
  id: string
  position: { x: number; y: number }
  measured?: { width?: number; height?: number }
}

/**
 * 読める倍率で開いたときに見せるノード. 全体が枠に入るなら undefined (全体を見せる).
 * 入らないなら, 入力 (一番左のノード) を基準に, 枠に収まるノードだけを返す. データは
 * 左から右へ流れるので, 入力から読み始められるようにするため. 横と縦のそれぞれで,
 * 入らない向きだけを絞る. around (見せたいノードの名前) があれば, 入力の代わりにそれを基準にする
 */
export function startNodes(
  nodes: PlacedNode[],
  width: number,
  height: number,
  around: string | null = null,
): string[] | undefined {
  if (nodes.length === 0 || width <= 0 || height <= 0) return undefined
  const widthOf = (node: PlacedNode) => node.measured?.width ?? NODE_WIDTH
  const heightOf = (node: PlacedNode) => node.measured?.height ?? NODE_HEIGHT
  // 余白を除いて, 読める倍率で見える範囲 (キャンバスの座標)
  const visibleWidth = width / (1 + READABLE_PADDING) / READABLE_ZOOM
  const visibleHeight = height / (1 + READABLE_PADDING) / READABLE_ZOOM
  const left = Math.min(...nodes.map((node) => node.position.x))
  const right = Math.max(...nodes.map((node) => node.position.x + widthOf(node)))
  const top = Math.min(...nodes.map((node) => node.position.y))
  const bottom = Math.max(...nodes.map((node) => node.position.y + heightOf(node)))
  const fitsWidth = right - left <= visibleWidth
  const fitsHeight = bottom - top <= visibleHeight
  if (fitsWidth && fitsHeight) return undefined

  // 基準のノード (around が無ければ, 一番左の入力. 同じ位置なら上のもの)
  const anchor =
    nodes.find((node) => node.id === around) ??
    nodes.reduce((best, node) =>
      node.position.x < best.position.x ||
      (node.position.x === best.position.x && node.position.y < best.position.y)
        ? node
        : best,
    )
  // 横は, 基準のノードから右の範囲. 縦は, 基準のノードの真ん中を中心にした範囲
  const middle = anchor.position.y + heightOf(anchor) / 2
  const windowTop = middle - visibleHeight / 2
  const windowBottom = middle + visibleHeight / 2
  const shown = nodes.filter(
    (node) =>
      node === anchor ||
      ((fitsWidth ||
        (node.position.x >= anchor.position.x &&
          node.position.x + widthOf(node) - anchor.position.x <= visibleWidth)) &&
        (fitsHeight ||
          (node.position.y >= windowTop && node.position.y + heightOf(node) <= windowBottom))),
  )
  return shown.map((node) => node.id)
}

/** 大きさ (幅と高さ) */
export interface Size {
  width: number
  height: number
}

/**
 * キャンバスの枠が画面に出ているか. ② がたたまれている間は枠の大きさが 0 になる. frame は
 * 自分で測った枠の大きさ (undefined はまだ測っていない). ResizeObserver が無い環境 (テストの
 * jsdom) では測れないので, 出ているとみなす (合わせが止まらないように)
 */
export function frameShown(frame: Size | undefined, observable: boolean): boolean {
  if (!observable) return true
  return frame !== undefined && frame.width > 0 && frame.height > 0
}

/**
 * 読める倍率に合わせてよいか. 画面のノード (ids) が全て React Flow に入って大きさが測れ, 枠にも
 * 大きさがあるときだけ true. 定義を開いた直後は, React Flow がまだ前のノードを持っていたり,
 * 新しいノードを測っていなかったりする. そのまま合わせると, 入らないモデルでも全体の真ん中に
 * 合わせてしまい, 入力の側が枠の外に出る. domSize を渡すと, 今の DOM のノードの大きさが測った
 * 大きさと同じかも見る (前の定義と同じ名前のノードは, 前に測った大きさが残っているため)
 */
export function readyToFit(
  ids: string[],
  lookup: ReadonlyMap<string, { measured: { width?: number; height?: number } }>,
  width: number,
  height: number,
  domSize?: (id: string) => Size | undefined,
): boolean {
  if (width <= 0 || height <= 0 || lookup.size !== ids.length) return false
  return ids.every((id) => {
    const measured = lookup.get(id)?.measured
    if (!measured?.width || !measured.height) return false
    if (!domSize) return true
    const actual = domSize(id)
    return (
      actual !== undefined &&
      Math.abs(actual.width - measured.width) < 1 &&
      Math.abs(actual.height - measured.height) < 1
    )
  })
}

/** 描画ごとの確認の結果 (ready: 合わせる, wait: 次の描画でもう一度, cancel: 合わせずにやめる) */
export type FrameCheck = 'ready' | 'wait' | 'cancel'

/** 描画ごとの確認の時間の区切りと, 描画の予定の取り方 */
export interface FrameOptions {
  /** 測り終えるのを待つ時間 (ミリ秒). 過ぎたら今の大きさで合わせる */
  limitMs?: number
  /** 上限で合わせた後に, 測り終えるのを待つ時間 (ミリ秒). 過ぎたら合わせ直さない */
  settleMs?: number
  /** 上限で合わせた後に測り終えたら, 一度だけ呼ぶ (無ければ上限で合わせて終える) */
  refit?: () => void
  /** 上限で合わせた後から始めるか (描き直しで確認が止まった後に, 続きを確かめる場合) */
  late?: boolean
  now?: () => number
  schedule?: (callback: () => void) => number
  cancel?: (id: number) => void
}

/** 測り終えるのを待つ時間の既定 (ミリ秒). 負荷が高い PC でも測り終える長さにする */
export const FIT_LIMIT_MS = 2000

/** 上限で合わせた後に, 測り終えるのを待つ時間の既定 (ミリ秒) */
export const REFIT_LIMIT_MS = 10000

/**
 * check を次の描画ごとに呼び, ready になれば fit を呼ぶ (引数は false). limitMs を過ぎても wait が
 * 続いたら, 今の大きさで fit を呼ぶ (引数は true) (測り直しが知らされずに止まらないように). 回数でなく時間で区切るのは, 負荷が
 * 高い PC では描画の間が長く, 回数では測り終える前に合わせてしまうため.
 * refit を渡すと, 上限で合わせた後も settleMs の間は確認を続け, ready になったら refit を一度だけ
 * 呼ぶ (測り終えた大きさで合わせ直す). check の引数は上限で合わせた後か. cancel なら何もしない.
 * 返す関数で, 続けて取った分も含めて止める
 */
export function checkEachFrame(
  check: (late: boolean) => FrameCheck,
  fit: (timedOut: boolean) => void,
  {
    limitMs = FIT_LIMIT_MS,
    settleMs = REFIT_LIMIT_MS,
    refit,
    late: startLate = false,
    now = () => performance.now(),
    schedule = (callback) => window.requestAnimationFrame(callback),
    cancel = (id) => window.cancelAnimationFrame(id),
  }: FrameOptions = {},
): () => void {
  let late = startLate
  let started = now()
  let id = 0
  const step = () => {
    const result = check(late)
    if (result === 'cancel') return
    if (result === 'ready') {
      if (late) refit?.()
      else fit(false)
      return
    }
    const elapsed = now() - started
    if (!late && elapsed >= limitMs) {
      fit(true)
      if (!refit) return
      late = true
      started = now()
    } else if (late && elapsed >= settleMs) {
      return
    }
    id = schedule(step)
  }
  id = schedule(step)
  return () => cancel(id)
}

/**
 * キャンバスを読める倍率で開く関数を返す. 全体が入れば全体を真ん中に, 入らなければ
 * 入力の側 (around があれば, そのノードの周り) を見せる. ノードを測ってから呼ぶ (readyToFit.
 * 測る前に呼ぶと, 見せるノードを前のノードや見積もりの大きさで選んでしまう)
 */
export function useReadableView() {
  const flow = useReactFlow()
  const store = useStoreApi()
  // animate: 動かして合わせるか (最初の表示では動かさない. 動いている間に部品を置くと,
  // 見えている範囲の外に置くため)
  return useCallback(
    (animate = true, around: string | null = null) => {
      const { width, height } = store.getState()
      const ids = startNodes(flow.getNodes(), width, height, around)
      void flow.fitView({
        duration: animate ? 200 : 0,
        minZoom: READABLE_ZOOM,
        maxZoom: READABLE_ZOOM,
        padding: READABLE_PADDING,
        nodes: ids?.map((id) => ({ id })),
      })
    },
    [flow, store],
  )
}
