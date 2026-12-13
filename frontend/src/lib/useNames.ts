import { useQuery } from '@tanstack/react-query'

import { useApi } from '../api/client'

/** 読む前と読めないときの名前の表 (画面はキーをそのまま出す) */
const NO_NAMES: Readonly<Record<string, string>> = {}

/**
 * タスクの名前の表を返す
 *
 * 名前は画面に持たず, バックエンドの `/api/names` から 1 回だけ読む (ML-Quest の表).
 * 読むまでと読めないときは空の表で, 画面はタスクのキーをそのまま出す
 */
export function useTaskNames(): Readonly<Record<string, string>> {
  const api = useApi()
  const names = useQuery({ queryKey: ['names'], queryFn: api.names, staleTime: Infinity })
  return names.data?.tasks ?? NO_NAMES
}
