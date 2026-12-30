import { ReactFlowProvider } from '@xyflow/react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { UNIT_DRAG_TYPE } from '../../lib/flow'
import type { Spec } from '../../lib/graph'
import { ThemeProvider } from '../../lib/theme'
import type { FrameCheck, FrameOptions } from '../../lib/viewport'
import { Canvas } from './Canvas'

// 描画ごとの確認の呼び出し (最後のものを手で進める)
interface FrameCall {
  check: (late: boolean) => FrameCheck
  fit: (timedOut: boolean) => void
  options: FrameOptions
}
const frameCalls: FrameCall[] = []
const showReadable = vi.fn()

// jsdom はノードの大きさを測れないので, 測り終えたとみなし, 描画ごとの確認は手で進める
vi.mock('../../lib/viewport', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../lib/viewport')>()
  return {
    ...actual,
    readyToFit: () => true,
    checkEachFrame: (
      check: FrameCall['check'],
      fit: FrameCall['fit'],
      options: FrameOptions = {},
    ) => {
      frameCalls.push({ check, fit, options })
      return () => undefined
    },
    useReadableView: () => showReadable,
  }
})

/** 入力から出力へそのままつなぐ定義 */
const SPEC: Spec = {
  format_version: 1,
  inputs: { x: { shape: [8, 3], ui: { x: 40, y: 160 } } },
  nodes: {},
  outputs: { y: 'x' },
}

function canvasOf(
  onDropUnit: (unit: string, position: { x: number; y: number }) => void,
  placeRequest: number,
  fitAround?: string,
) {
  return (
    <ThemeProvider>
      <ReactFlowProvider>
        <div style={{ width: 800, height: 600 }}>
          <Canvas
            spec={SPEC}
            units={new Map()}
            check={undefined}
            selected={null}
            onChange={vi.fn()}
            onSelect={vi.fn()}
            onDropUnit={onDropUnit}
            fitRequest={1}
            fitAround={fitAround}
            placeRequest={placeRequest}
          />
        </div>
      </ReactFlowProvider>
    </ThemeProvider>
  )
}

function renderCanvas(onDropUnit = vi.fn()) {
  const { rerender } = render(canvasOf(onDropUnit, 0))
  // 部品の一覧で部品を押して置いたとき (置いた回数を 1 増やす)
  const place = (count: number) => rerender(canvasOf(onDropUnit, count))
  return { onDropUnit, place }
}

/** 測り終える前に時間の上限で合わせ, 測り終えた後の確認の呼び出しを返す */
function fitAtLimit(): FrameCall {
  const first = frameCalls.at(-1)!
  first.fit(true)
  // 上限で合わせた後に描き直されていれば, 続きの確認は新しい呼び出しになる
  return frameCalls.at(-1)!
}

beforeEach(() => {
  frameCalls.length = 0
  showReadable.mockClear()
  // jsdom は大きさを測れない. そこで, ResizeObserver がキャンバスの枠の監視を始めたらすぐ通知し,
  // 枠は画面に出ている大きさとする. ノードの監視では通知しない (jsdom では React Flow がノードを測れないため)
  vi.stubGlobal(
    'ResizeObserver',
    class {
      private readonly callback: (entries: unknown[]) => void
      constructor(callback: (entries: unknown[]) => void) {
        this.callback = callback
      }
      observe(target: Element) {
        if (target.classList.contains('react-flow')) this.callback([])
      }
      unobserve() {}
      disconnect() {}
    },
  )
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue(
    DOMRect.fromRect({ width: 800, height: 600 }),
  )
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('Canvas の読める倍率への合わせ直し', () => {
  it('上限で合わせた後に測り終えたら, 一度だけ合わせ直す', () => {
    renderCanvas()
    expect(frameCalls.length).toBeGreaterThan(0)
    const late = fitAtLimit()
    // 最初に描いたときは動かさずに合わせる
    expect(showReadable).toHaveBeenCalledTimes(1)
    expect(showReadable).toHaveBeenLastCalledWith(false, null)
    expect(late.check(true)).toBe('ready')
    late.options.refit?.()
    expect(showReadable).toHaveBeenCalledTimes(2)
    // 合わせ直した後は, もう合わせ直さない
    expect(late.check(true)).toBe('cancel')
  })

  it('見せたいノードがあれば, 合わせるときも合わせ直すときも, その周りを見せる', () => {
    render(canvasOf(vi.fn(), 0, 'x'))
    const late = fitAtLimit()
    expect(showReadable).toHaveBeenLastCalledWith(false, 'x')
    late.options.refit?.()
    expect(showReadable).toHaveBeenCalledTimes(2)
    expect(showReadable).toHaveBeenLastCalledWith(false, 'x')
  })

  it('上限で合わせた後にドラッグで部品を置いたら, 測り終えても合わせ直さない', () => {
    const { onDropUnit } = renderCanvas()
    const late = fitAtLimit()
    fireEvent.drop(screen.getByLabelText('モデルのキャンバス'), {
      clientX: 400,
      clientY: 300,
      dataTransfer: {
        types: [UNIT_DRAG_TYPE],
        getData: (type: string) => (type === UNIT_DRAG_TYPE ? 'nn.Linear' : ''),
      },
    })
    expect(onDropUnit).toHaveBeenCalledWith('nn.Linear', expect.anything())
    // 置いた部品が見えたままになるよう, 測り終えた後の合わせ直しは取り下げる
    expect(late.check(true)).toBe('cancel')
    expect(frameCalls.at(-1)!.check(true)).toBe('cancel')
  })

  it('上限で合わせた後に部品の一覧で部品を押して置いたら, 測り終えても合わせ直さない', () => {
    const { place } = renderCanvas()
    const late = fitAtLimit()
    place(1)
    expect(late.check(true)).toBe('cancel')
    expect(frameCalls.at(-1)!.check(true)).toBe('cancel')
  })

  it('置いた回数が変わらなければ, 描き直しても合わせ直しを取り下げない', () => {
    const { place } = renderCanvas()
    fitAtLimit()
    place(0)
    expect(frameCalls.at(-1)!.check(true)).toBe('ready')
  })
})
