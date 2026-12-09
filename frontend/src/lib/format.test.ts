import { describe, expect, it } from 'vitest'

import { formatTime, shortPath, withoutEnd } from './format'

describe('shortPath', () => {
  it('ホームの下を ~ にする', () => {
    expect(shortPath('/Users/alice/ml-projects/churn', '/Users/alice')).toBe('~/ml-projects/churn')
    expect(shortPath('/home/runner/work/x', '/home/runner')).toBe('~/work/x')
    expect(shortPath('/Users/alice', '/Users/alice')).toBe('~')
    expect(shortPath('/Users/John Doe/x', '/Users/John Doe')).toBe('~/x')
    expect(shortPath('/Users/alice/x', '/Users/alice/')).toBe('~/x')
  })

  it('ホームでない場所は, 名前の形が似ていても縮めない', () => {
    expect(shortPath('/home/datasets/x', '/home/runner')).toBe('/home/datasets/x')
    expect(shortPath('/Users/Shared/data', '/Users/alice')).toBe('/Users/Shared/data')
    expect(shortPath('/Users/alice2/x', '/Users/alice')).toBe('/Users/alice2/x')
  })

  it('ホームを受け取るまでと受け取れないときは, 全体のパスのまま返す', () => {
    expect(shortPath('/Users/alice/x')).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', null)).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', '')).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', '/')).toBe('/Users/alice/x')
  })

  it('ホームの外と相対パスはそのまま返す', () => {
    expect(shortPath('/private/tmp/x', '/Users/alice')).toBe('/private/tmp/x')
    expect(shortPath('outputs/dataset', '/Users/alice')).toBe('outputs/dataset')
  })
})

describe('withoutEnd', () => {
  it('文末の「。」か「.」を外し, 末尾の空白も落とす', () => {
    expect(withoutEnd('')).toBe('')
    expect(withoutEnd('読めません')).toBe('読めません')
    expect(withoutEnd('読めません。')).toBe('読めません')
    expect(withoutEnd('read failed.')).toBe('read failed')
    expect(withoutEnd('読めません。  \n')).toBe('読めません')
    expect(withoutEnd('読めません  ')).toBe('読めません')
  })
})

describe('formatTime', () => {
  it('時刻を日本語の形の日付と時刻にする', () => {
    expect(formatTime('2026-12-09T11:21:47+09:00')).toMatch(/^2026\/12\/\d{1,2} \d{1,2}:\d{2}$/)
  })

  it('空なら空の文字にし, 読めなければそのまま返す', () => {
    expect(formatTime(null)).toBe('')
    expect(formatTime('不明')).toBe('不明')
  })
})
