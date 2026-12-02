import { useQuery } from '@tanstack/react-query'
import { useCallback } from 'react'

import { useApi } from '../api/client'
import { shortPath } from './format'

/**
 * 場所をホームの下を ~ にした短い形にする関数を返す
 *
 * ホームは `/api/info` から受け取る (1 回だけ読む).
 * 受け取るまでと受け取れないときは全体のパスのまま返す
 */
export function useShortPath(): (path: string) => string {
  const api = useApi()
  const info = useQuery({ queryKey: ['info'], queryFn: api.info, staleTime: Infinity })
  const home = info.data?.home
  return useCallback((path: string) => shortPath(path, home), [home])
}
