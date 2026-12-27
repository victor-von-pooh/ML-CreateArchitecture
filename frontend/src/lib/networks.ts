import { useQuery } from '@tanstack/react-query'

import { useApi, type ProjectNetwork } from '../api/client'
import { problemIdOf } from './stage'

/** 2 つ以上のモデルを一緒に学ぶ課題の, 定義のファイルを持つモデル */
export interface Networks {
  /** 問題の設定のファイル */
  problem: string
  /** 選ぶまで開くモデルの名前 */
  first: string
  items: ProjectNetwork[]
}

/**
 * ML-Studio で選んだ問題が 2 つ以上のモデルを学ぶ課題なら, 直すモデルの候補を返す.
 * モデルが 1 つの課題, 問題を選んでいない間, 読めなかった間は null (選ぶ欄を出さない)
 */
export function useNetworks(project: string | null): Networks | null {
  const api = useApi()
  const problems = useQuery({
    queryKey: ['problems'],
    queryFn: api.listProblems,
    enabled: project !== null,
    retry: false,
  })
  const entry = problems.data?.problems.find((item) => problemIdOf(item.path) === project)
  const path = entry?.usable && entry.composed ? entry.path : null
  const target = useQuery({
    queryKey: ['networks', path],
    queryFn: () => api.projectTarget(path ?? '', ''),
    enabled: path !== null,
    retry: false,
  })
  const items = target.data?.networks ?? []
  if (path === null || items.length < 2) return null
  return { problem: path, first: target.data?.network ?? items[0]!.name, items }
}

/** 選ぶ欄に出す名前 (普通に学習するモデルでなければ, 短い語を添える) */
export function networkLabel(item: ProjectNetwork): string {
  return item.mark ? `${item.name}（${item.mark}）` : item.name
}
