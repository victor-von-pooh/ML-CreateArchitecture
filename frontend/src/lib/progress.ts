import { useQuery, type QueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

import { useApi } from '../api/client'
import { STAGE_NAMES, type StageKey } from './stage'

/** この段階が要らない問題 (`skip`) で出す文 */
export const SKIP_TEXT = 'この問題ではモデルの定義が要りません'

/** 戻る段階の鍵に絞る (知らない鍵は null. ボタンを出さず文だけにする) */
export function backStage(back: string | null | undefined): StageKey | null {
  if (back === undefined || back === null) return null
  if (!Object.hasOwn(STAGE_NAMES, back)) return null
  return back as StageKey
}

/**
 * 殻で選んだ問題の進み (`GET /api/progress`) を読む. 問題を選んでいないときは読まない.
 * 読めない (404, 422 など) ときは再読み込みをせず, 呼び出し側は何も出さない
 */
export function useProgress(project: string | null) {
  const api = useApi()
  return useQuery({
    queryKey: ['progress', project],
    queryFn: () => api.getProgress(project ?? ''),
    enabled: project !== null,
    retry: false,
  })
}

/**
 * 段階の物が変わったときの知らせ. 部品の進みの読みを古くしてから (単独でも), 殻に知らせる
 */
export function useProgressChange(
  queryClient: QueryClient,
  onProgressChange: (() => void) | undefined,
): () => void {
  return useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: ['progress'] })
    onProgressChange?.()
  }, [queryClient, onProgressChange])
}
