import { useQuery, type QueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

import { useApi } from '../api/client'
import { STAGE_NAMES, type StageKey } from './stage'

/** 戻る段階の鍵に絞る (知らない鍵は null. ボタンを出さず文だけにする) */
export function backStage(back: string | null | undefined): StageKey | null {
  if (back === undefined || back === null) return null
  if (!Object.hasOwn(STAGE_NAMES, back)) return null
  return back as StageKey
}

/**
 * ML-Studio で選んだ問題の進み (`GET /api/progress`) を読む. 問題を選んでいないときは読まない.
 * 読めない (404, 422 など) ときは再読み込みをせず, 読み直しが失敗したときも古い値は使わず,
 * 呼び出し側は何も出さない (undefined)
 */
export function useProgress(project: string | null) {
  const api = useApi()
  const query = useQuery({
    queryKey: ['progress', project],
    queryFn: () => api.getProgress(project ?? ''),
    enabled: project !== null,
    retry: false,
  })
  return query.isError ? undefined : query.data
}

/**
 * 段階の物が変わったときの知らせ. 部品の進みの読みを古くしてから (単独でも), ML-Studio の画面に知らせる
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
