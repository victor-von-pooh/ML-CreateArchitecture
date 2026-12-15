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

/**
 * 項目の種類 (正解の種類) の名前の表を返す
 *
 * タスクの名前と同じく `/api/names` から 1 回だけ読む (ML-EDA の表). 読むまでと読めないときは
 * 空の表で, 画面は種類の値をそのまま出す
 */
export function useEntryNames(): Readonly<Record<string, string>> {
  const api = useApi()
  const names = useQuery({ queryKey: ['names'], queryFn: api.names, staleTime: Infinity })
  return names.data?.entries ?? NO_NAMES
}

/**
 * 学習済みの重みのライセンスの分類の名前の表を返す
 *
 * タスクの名前と同じく `/api/names` から 1 回だけ読む (ML-ModelControl の表). 読むまでと読めない
 * ときは空の表で, 画面は分類の値 (commercial など) をそのまま出す
 */
export function useLicenseNames(): Readonly<Record<string, string>> {
  const api = useApi()
  const names = useQuery({ queryKey: ['names'], queryFn: api.names, staleTime: Infinity })
  return names.data?.licenses ?? NO_NAMES
}
