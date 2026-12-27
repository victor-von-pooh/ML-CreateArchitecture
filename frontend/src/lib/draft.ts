// 保存していない定義の下書き (ブラウザの localStorage に, 画面と問題ごとに残す)

import { useEffect, useRef } from 'react'

import type { Spec } from './graph'

// 保存していない定義の下書きを置くブラウザの保存場所の名前 (画面ごとの下書きの辞書)
const DRAFT_KEY = 'ml-createarchitecture:drafts'
// 画面 (タブ) ごとの目印を置く場所 (読み込み直しても同じタブなら同じ目印)
const TAB_KEY = 'ml-createarchitecture:tab'
// 下書きを戻せる期間 (それより古いものは出さずに消す)
const DRAFT_DAYS = 14

/** 保存していない定義の下書き (どの画面のものか) */
export interface Draft {
  spec: Spec
  fileName: string
  /** 保存する名前の欄に打った, まだ保存していない名前 (打っていなければ無し) */
  saveName?: string
  ownFile: string | null
  /** 画面の定義が属する問題の識別子 (問題を選んでいない間の下書きは無し) */
  project?: string
  /** 段に分けた問題で選んだ段の名前 (段に分けていない問題と, 問題の無い下書きは無し) */
  part?: string
  /** 2 つ以上のモデルを学ぶ課題で, 選んで開いたモデルの名前 (選んでいなければ無し) */
  network?: string
  time: string
  /** 下書きを置く場所の目印 (画面と問題ごと) */
  tab: string
}

/** 下書きが属する問題 (問題を選んでいない間は project が null) */
export interface DraftScope {
  project: string | null
  part: string | null
}

/** 下書きの中の, 属する問題の欄 (問題の無い下書きは空) */
export function scopeFields(scope: DraftScope): Pick<Draft, 'project' | 'part'> {
  if (scope.project === null) return {}
  return { project: scope.project, ...(scope.part !== null ? { part: scope.part } : {}) }
}

/** 下書きが問題に属するか */
export function inScope(draft: Pick<Draft, 'project' | 'part'>, scope: DraftScope): boolean {
  if (scope.project === null) return draft.project === undefined
  return draft.project === scope.project && (draft.part ?? null) === scope.part
}

/** この画面の, 問題の下書きを置く場所の目印 (問題を選んでいなければ画面の目印) */
export function draftKey(scope: DraftScope): string {
  if (scope.project === null) return tabId()
  const part = scope.part === null ? '' : `:part:${encodeURIComponent(scope.part)}`
  return `${tabId()}:project:${scope.project}${part}`
}

/** この画面 (タブ) の目印 */
export function tabId(): string {
  try {
    let id = window.sessionStorage.getItem(TAB_KEY)
    if (!id) {
      id = `${Date.now()}-${Math.random().toString(36).slice(2)}`
      window.sessionStorage.setItem(TAB_KEY, id)
    }
    return id
  } catch {
    return 'tab'
  }
}

/** 下書きの辞書を読む (読めない場合は空. 形の合わない下書きと古い下書きは除く) */
function readDrafts(): Record<string, Draft> {
  try {
    const value = JSON.parse(window.localStorage.getItem(DRAFT_KEY) ?? '{}') as Record<
      string,
      Partial<Draft>
    >
    const limit = Date.now() - DRAFT_DAYS * 24 * 60 * 60 * 1000
    const drafts: Record<string, Draft> = {}
    for (const [tab, item] of Object.entries(value ?? {})) {
      const spec = item?.spec as Partial<Spec> | undefined
      const time = Date.parse(String(item?.time))
      if (
        spec &&
        typeof spec === 'object' &&
        spec.nodes &&
        typeof spec.nodes === 'object' &&
        spec.inputs &&
        typeof spec.inputs === 'object' &&
        typeof item.fileName === 'string' &&
        (item.ownFile === null || typeof item.ownFile === 'string') &&
        (item.saveName === undefined || typeof item.saveName === 'string') &&
        (item.project === undefined || typeof item.project === 'string') &&
        (item.part === undefined || typeof item.part === 'string') &&
        (item.network === undefined || typeof item.network === 'string') &&
        Number.isFinite(time) &&
        time > limit
      ) {
        drafts[tab] = { ...(item as Draft), tab }
      }
    }
    return drafts
  } catch {
    return {}
  }
}

/**
 * 戻すかを聞く下書き (問題の下書きのうち一番新しいもの. 無ければ null)
 *
 * 他の画面の下書きは, この画面の下書きより新しいときだけ出る
 *
 * @param scope - 開いた問題 (選んでいなければ project が null)
 */
export function readDraft(scope: DraftScope): Draft | null {
  const own = draftKey(scope)
  const found = Object.values(readDrafts())
    .filter((draft) => inScope(draft, scope))
    // 同じ時刻ならこの画面の下書きが先
    .sort((a, b) => b.time.localeCompare(a.time) || Number(b.tab === own) - Number(a.tab === own))
  return found[0] ?? null
}

/**
 * 問題の下書きを全ての画面の分まで消す
 *
 * @param scope - 消す問題
 * @param until - この時刻より新しい下書きは残す (無ければ全て消す)
 */
export function clearScopeDrafts(scope: DraftScope, until?: string): void {
  try {
    const drafts = readDrafts()
    const kept = Object.fromEntries(
      Object.entries(drafts).filter(
        ([, draft]) => !inScope(draft, scope) || (until !== undefined && draft.time > until),
      ),
    )
    if (Object.keys(kept).length === Object.keys(drafts).length) return
    window.localStorage.setItem(DRAFT_KEY, JSON.stringify(kept))
  } catch {
    // 保存場所が使えない場合は何もしない
  }
}

/**
 * 下書きを書く (書けない場合は古い下書きを残さないように消す)
 *
 * @param draft - 書く下書き
 * @param tab - 書く場所の目印 (既定は下書きの問題の, この画面の目印)
 */
export function writeDraft(
  draft: Omit<Draft, 'tab'>,
  tab = draftKey({ project: draft.project ?? null, part: draft.part ?? null }),
): void {
  try {
    window.localStorage.setItem(
      DRAFT_KEY,
      JSON.stringify({ ...readDrafts(), [tab]: { ...draft, tab } }),
    )
  } catch {
    clearDraft(tab)
  }
}

/** 下書きを消す (目印は draftKey か下書きの tab) */
export function clearDraft(tab: string): void {
  try {
    const drafts = readDrafts()
    if (!(tab in drafts)) return
    delete drafts[tab]
    window.localStorage.setItem(DRAFT_KEY, JSON.stringify(drafts))
  } catch {
    // 保存場所が使えない場合は何もしない
  }
}

/**
 * 保存していない変更を, 少し待ってから下書きに書く. 部品が外されるときと `flushKey` が
 * 替わるときは待たずに書く
 *
 * ML-Studio の画面の中で段階を移ると部品が外され, ページを閉じないので `beforeunload` の確認が出ない.
 * ML-Studio でプロジェクトを替えたときも, そのまま段階を移ることがある. 待つ間の変更を黙って
 * 捨てないように, そのときに書きかけを書く. 前の下書きを戻すかを聞いている間 (`asking` が
 * null でない) は待って書かず, 外されるときと `flushKey` が替わるときだけ書く (聞いている
 * 下書きがこの画面のものなら, 上書きせずに同じ問題の別の下書きとして書く).
 * 下書きは `next` の問題 (`project` と `part`) の, この画面の目印に書く. 変更がある間に問題が
 * 替わった (書きかけを選んだ問題のものにした) ときは, 前の問題に書いた下書きを消す
 *
 * @param dirty - 保存していない変更があるか
 * @param next - 書く下書き (dirty が false の場合は使わない. 問題を持たなければ問題の無い下書き)
 * @param asking - 戻すかを聞いている下書き (聞いていなければ null)
 * @param flushKey - 替わったときに待たずに書く値 (ML-Studio で選んだ問題の設定)
 * @param delay - 待つ時間 (ミリ秒)
 */
export function useDraftWriter(
  dirty: boolean,
  next: Omit<Draft, 'tab' | 'time'>,
  asking: Draft | null,
  flushKey: unknown = null,
  delay = 1000,
): void {
  // まだ書いていない下書きと, 聞いている下書き (書くものが無ければ null)
  const pending = useRef<Omit<Draft, 'tab' | 'time'> | null>(null)
  const askingRef = useRef<Draft | null>(asking)
  const { spec, fileName, saveName, ownFile, network } = next
  const project = next.project ?? null
  const part = next.part ?? null
  // 聞いている下書きがこの画面のものの間に書く, 別の下書きの目印 (書いていなければ null)
  const aside = useRef<string | null>(null)
  // 今の変更を書いた, この画面の目印 (書いていないか, 変更が無くなったら null)
  const written = useRef<string | null>(null)
  // 今の変更を書いた目印の記録 (変更がある間に問題が替わったら, 前の問題の下書きを削除)
  const remember = (key: string) => {
    if (written.current !== null && written.current !== key) clearDraft(written.current)
    written.current = key
  }
  // 聞き終えて今の変更をこの画面の目印で扱うようになったら, 別に書いた下書きを消す
  const dropAside = () => {
    if (aside.current === null) return
    clearDraft(aside.current)
    aside.current = null
  }
  // まだ書いていない下書きを待たずに書く
  const flush = useRef(() => {
    const item = pending.current
    if (item === null) return
    pending.current = null
    const shown = askingRef.current
    const own = draftKey({ project: item.project ?? null, part: item.part ?? null })
    const besideShown = shown !== null && shown.tab === own
    if (besideShown) {
      aside.current ??= `${own}:${Date.now()}`
      writeDraft({ ...item, time: new Date().toISOString() }, aside.current)
      return
    }
    writeDraft({ ...item, time: new Date().toISOString() }, own)
    remember(own)
    // この画面の目印で書いた場合は, 聞いている間に別に書いた下書きは要らない
    dropAside()
  })
  // 最後に扱った, この画面の目印 (問題が替わったかを見るため)
  const lastOwn = useRef<string | null>(null)
  useEffect(() => {
    askingRef.current = asking
    const scope = { project, part }
    const own = draftKey(scope)
    // 問題が替わったら, 前の問題に別に書いた下書きは前の問題の物として残す (次にその問題を
    // 開いたときに聞くため)
    if (lastOwn.current !== null && lastOwn.current !== own) aside.current = null
    lastOwn.current = own
    // 変更を元に戻して保存した時点と同じになった場合は, 下書きも消す (前の
    // 画面の下書きを戻すかを聞いている間は消さない)
    if (!dirty) {
      pending.current = null
      written.current = null
      if (asking === null) {
        clearDraft(own)
        dropAside()
      }
      return
    }
    const item = {
      spec,
      fileName,
      ...(saveName ? { saveName } : {}),
      ownFile,
      ...(network !== undefined ? { network } : {}),
      ...scopeFields(scope),
    }
    pending.current = item
    // 前の下書きを戻すかを聞いている間は, 前の下書きを上書きしない
    if (asking !== null) return
    const timer = window.setTimeout(() => {
      writeDraft({ ...item, time: new Date().toISOString() }, own)
      remember(own)
      dropAside()
      pending.current = null
    }, delay)
    return () => window.clearTimeout(timer)
  }, [dirty, spec, fileName, saveName, ownFile, network, project, part, asking, delay])
  // flushKey が替わったときは, まだ書いていない変更を待たずに書く (最初は書かない)
  const lastKey = useRef(flushKey)
  useEffect(() => {
    if (Object.is(lastKey.current, flushKey)) return
    lastKey.current = flushKey
    flush.current()
  }, [flushKey])
  // 外されるときも, まだ書いていない変更を待たずに書く
  useEffect(() => {
    const write = flush.current
    return () => write()
  }, [])
}
