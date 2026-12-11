import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  clearScopeDrafts,
  readDraft,
  tabId,
  useDraftWriter,
  writeDraft,
  type Draft,
  type DraftScope,
} from './draft'
import { emptySpec, type Spec } from './graph'

/** 部品を 1 つ置いた定義 */
function changed(): Spec {
  return { ...emptySpec(), nodes: { linear1: { unit: 'nn.Linear', args: {} } } } as Spec
}

/** 問題を選んでいない間の下書き */
const NONE: DraftScope = { project: null, part: null }

/** 書く下書き */
function nextOf(spec: Spec) {
  return { spec, fileName: 'model', ownFile: null }
}

describe('useDraftWriter', () => {
  beforeEach(() => {
    window.localStorage.clear()
    window.sessionStorage.clear()
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('変更は少し待ってから書く', () => {
    renderHook(() => useDraftWriter(true, nextOf(changed()), null))
    expect(readDraft(NONE)).toBeNull()
    act(() => {
      vi.advanceTimersByTime(1000)
    })
    expect(Object.keys(readDraft(NONE)?.spec.nodes ?? {})).toEqual(['linear1'])
  })

  it('変更してすぐ外すと, 待たずに書く', () => {
    const { unmount } = renderHook(() => useDraftWriter(true, nextOf(changed()), null))
    unmount()
    const draft = readDraft(NONE)
    expect(draft?.tab).toBe(tabId())
    expect(Object.keys(draft?.spec.nodes ?? {})).toEqual(['linear1'])
  })

  it('変更が無ければ, 外しても書かない', () => {
    const { unmount } = renderHook(() => useDraftWriter(false, nextOf(emptySpec()), null))
    unmount()
    expect(readDraft(NONE)).toBeNull()
  })

  it('聞いている間は待って書かず, 外すときに前の下書きを残して書く', () => {
    // この画面の前の下書き (戻すかを聞いている)
    writeDraft({
      spec: emptySpec('old'),
      fileName: 'old',
      ownFile: null,
      time: new Date().toISOString(),
    })
    const asking = readDraft(NONE) as Draft
    const { unmount } = renderHook(() => useDraftWriter(true, nextOf(changed()), asking))
    act(() => {
      vi.advanceTimersByTime(5000)
    })
    expect(readDraft(NONE)?.fileName).toBe('old')
    unmount()
    // 前の下書きはこの画面の下書きのまま残し, 聞いている間の変更は別の画面の下書きとして書く
    const drafts = JSON.parse(
      window.localStorage.getItem('ml-createarchitecture:drafts') ?? '{}',
    ) as Record<string, Draft>
    expect(drafts[tabId()]?.fileName).toBe('old')
    const aside = Object.values(drafts).filter((item) => item.tab !== tabId())
    expect(aside.map((item) => Object.keys(item.spec.nodes))).toEqual([['linear1']])
  })

  it('聞き終えてすぐ外すと, この画面の印で書き, 別に書いた下書きを消す', () => {
    writeDraft({
      spec: emptySpec('old'),
      fileName: 'old',
      ownFile: null,
      time: new Date().toISOString(),
    })
    const asking = readDraft(NONE) as Draft
    const { rerender, unmount } = renderHook(
      ({ shown, key }: { shown: Draft | null; key: string }) =>
        useDraftWriter(true, nextOf(changed()), shown, key),
      { initialProps: { shown: asking as Draft | null, key: 'a' } },
    )
    // 聞いている間に ML-Studio で替えると, 別の画面の下書きとして書く
    rerender({ shown: asking, key: 'b' })
    // 「下書きを捨てる」で聞き終え, 待つ間 (1 秒以内) に外す
    rerender({ shown: null, key: 'b' })
    unmount()
    const drafts = JSON.parse(
      window.localStorage.getItem('ml-createarchitecture:drafts') ?? '{}',
    ) as Record<string, Draft>
    expect(Object.keys(drafts)).toEqual([tabId()])
    expect(Object.keys(drafts[tabId()]?.spec.nodes ?? {})).toEqual(['linear1'])
  })

  it('ML-Studio で選んだ問題が替わると, 待たずに書く', () => {
    const { rerender } = renderHook(
      ({ project }: { project: string | null }) =>
        useDraftWriter(true, nextOf(changed()), null, project),
      { initialProps: { project: 'aaaaaaaaaaaa' } },
    )
    expect(readDraft(NONE)).toBeNull()
    rerender({ project: 'bbbbbbbbbbbb' })
    expect(Object.keys(readDraft(NONE)?.spec.nodes ?? {})).toEqual(['linear1'])
  })
})

/** 下書きの辞書をそのまま読む */
function allDrafts(): Record<string, Draft> {
  return JSON.parse(window.localStorage.getItem('ml-createarchitecture:drafts') ?? '{}') as Record<
    string,
    Draft
  >
}

describe('問題ごとの下書き', () => {
  const A: DraftScope = { project: 'aaaaaaaaaaaa', part: null }
  const B: DraftScope = { project: 'bbbbbbbbbbbb', part: null }

  /** 問題の下書きを書く (time は時刻の文字列, tab は置く場所) */
  function put(scope: DraftScope, fileName: string, time: string, tab?: string) {
    writeDraft(
      {
        spec: emptySpec(fileName),
        fileName,
        ownFile: null,
        ...(scope.project !== null ? { project: scope.project } : {}),
        ...(scope.part !== null ? { part: scope.part } : {}),
        time,
      },
      tab,
    )
  }

  beforeEach(() => {
    window.localStorage.clear()
    window.sessionStorage.clear()
  })

  it('開いた問題の下書きだけを返し, 別の問題と問題の無い下書きは返さない', () => {
    const now = new Date().toISOString()
    put(B, 'b', now)
    put(NONE, 'none', now)
    expect(readDraft(A)).toBeNull()
    put(A, 'a', now)
    expect(readDraft(A)?.fileName).toBe('a')
    expect(readDraft(B)?.fileName).toBe('b')
    expect(readDraft(NONE)?.fileName).toBe('none')
  })

  it('段に分けた問題では, 選んだ段の下書きだけを返す', () => {
    const now = new Date().toISOString()
    put({ project: 'aaaaaaaaaaaa', part: '段 1' }, 'first', now)
    put({ project: 'aaaaaaaaaaaa', part: '段 2' }, 'second', now)
    expect(readDraft({ project: 'aaaaaaaaaaaa', part: '段 2' })?.fileName).toBe('second')
    expect(readDraft({ project: 'aaaaaaaaaaaa', part: '段 1' })?.fileName).toBe('first')
    // 段を選ばない問題の下書きとは混ざらないことの確認
    expect(readDraft(A)).toBeNull()
  })

  it('他の画面の下書きは, 同じ問題でこの画面の下書きより新しいときだけ返す', () => {
    const old = new Date(Date.now() - 60_000).toISOString()
    const now = new Date().toISOString()
    put(A, 'own', now)
    put(A, 'other-old', old, 'other-tab:project:aaaaaaaaaaaa')
    expect(readDraft(A)?.fileName).toBe('own')
    put(A, 'other-new', new Date(Date.now() + 1000).toISOString(), 'other-tab:project:aaaaaaaaaaaa')
    expect(readDraft(A)?.fileName).toBe('other-new')
  })

  it('問題の下書きを全ての画面の分まで消し, 指定した時刻より新しいものと別の問題は残す', () => {
    const old = new Date(Date.now() - 60_000).toISOString()
    const now = new Date().toISOString()
    put(A, 'own', old)
    put(A, 'other', now, 'other-tab:project:aaaaaaaaaaaa')
    put(B, 'b', old)
    clearScopeDrafts(A, old)
    expect(readDraft(A)?.fileName).toBe('other')
    clearScopeDrafts(A)
    expect(readDraft(A)).toBeNull()
    expect(readDraft(B)?.fileName).toBe('b')
  })

  it('問題を持つ変更は, その問題の下書きに書く', () => {
    vi.useFakeTimers()
    try {
      const { unmount } = renderHook(() =>
        useDraftWriter(true, { ...nextOf(changed()), project: 'aaaaaaaaaaaa' }, null),
      )
      unmount()
    } finally {
      vi.useRealTimers()
    }
    expect(readDraft(NONE)).toBeNull()
    expect(readDraft(B)).toBeNull()
    expect(Object.keys(readDraft(A)?.spec.nodes ?? {})).toEqual(['linear1'])
  })

  it('変更がある間に問題を替えると, 前の問題に書いた下書きを消して移す', () => {
    vi.useFakeTimers()
    try {
      const { rerender } = renderHook(
        ({ project }: { project?: string }) =>
          useDraftWriter(true, { ...nextOf(changed()), ...(project ? { project } : {}) }, null),
        { initialProps: {} as { project?: string } },
      )
      act(() => {
        vi.advanceTimersByTime(1000)
      })
      expect(readDraft(NONE)).not.toBeNull()
      rerender({ project: 'aaaaaaaaaaaa' })
      act(() => {
        vi.advanceTimersByTime(1000)
      })
    } finally {
      vi.useRealTimers()
    }
    expect(readDraft(NONE)).toBeNull()
    expect(Object.values(allDrafts()).map((item) => item.project)).toEqual(['aaaaaaaaaaaa'])
  })
})
