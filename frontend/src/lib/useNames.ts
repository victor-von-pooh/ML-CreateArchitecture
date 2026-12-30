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
 * データの種類 (反応の表など) の名前の表を返す
 *
 * タスクの名前と同じく `/api/names` から 1 回だけ読む (ML-EDA の表). 読むまでと読めないときは
 * 空の表で, 画面は種類の値 (reactions など) をそのまま出す
 */
export function useKindNames(): Readonly<Record<string, string>> {
  const api = useApi()
  const names = useQuery({ queryKey: ['names'], queryFn: api.names, staleTime: Infinity })
  return names.data?.kinds ?? NO_NAMES
}

/**
 * レシピの手順の名前の表を返す
 *
 * タスクの名前と同じく `/api/names` から 1 回だけ読む (ML-EDA の表). 読むまでと読めないときは
 * 空の表で, 画面は手順の値 (fix_length など) をそのまま出す
 */
export function useStepNames(): Readonly<Record<string, string>> {
  const api = useApi()
  const names = useQuery({ queryKey: ['names'], queryFn: api.names, staleTime: Infinity })
  return names.data?.steps ?? NO_NAMES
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

/**
 * 実験の状態 (run.json の status) の名前の表を返す
 *
 * タスクの名前と同じく `/api/names` から 1 回だけ読む (ML-Found の表). 表に無い状態は unknown の
 * 名前で出す. 読むまでと読めないときは空の表で, 画面は状態の値をそのまま出す
 */
export function useStateNames(): Readonly<Record<string, string>> {
  const api = useApi()
  const names = useQuery({ queryKey: ['names'], queryFn: api.names, staleTime: Infinity })
  return names.data?.states ?? NO_NAMES
}

/**
 * 実験の状態 (run.json の status) の名前 (useStateNames の表から引く). 表に無い状態は unknown の
 * 名前で, 表を読む前 (空の表) は状態の値のまま
 */
export function stateName(states: Readonly<Record<string, string>>, status: string): string {
  if (Object.hasOwn(states, status)) return states[status]!
  return Object.hasOwn(states, 'unknown') ? states.unknown! : status
}
