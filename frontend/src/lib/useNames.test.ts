import { expect, it } from 'vitest'

import { stateName } from './useNames'

/** バックエンドの /api/names が返す実験の状態の名前 (ML-Found の表と unknown) */
const STATES: Readonly<Record<string, string>> = {
  running: '実行中',
  completed: '完了',
  stopped: '中断',
  failed: '失敗',
  unknown: '未完了',
}

it('実験の状態の名前を表から引き, 表に無い状態は unknown の名前で出す', () => {
  expect(stateName(STATES, 'completed')).toBe('完了')
  expect(stateName(STATES, 'finishing')).toBe('未完了')
  // Object の持つ名前も表に無い状態として扱う
  expect(stateName(STATES, 'toString')).toBe('未完了')
})

it('表を読む前 (空の表) は状態の値のまま出す', () => {
  expect(stateName({}, 'completed')).toBe('completed')
  expect(stateName({}, 'finishing')).toBe('finishing')
})
