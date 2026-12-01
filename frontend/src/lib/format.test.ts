import { describe, expect, it } from 'vitest'

import { shortPath } from './format'

describe('shortPath', () => {
  it('ホームの下を ~ から始める', () => {
    expect(shortPath('/Users/someone/ml-projects/churn')).toBe('~/ml-projects/churn')
    expect(shortPath('/home/someone/data')).toBe('~/data')
    expect(shortPath('/Users/someone')).toBe('~')
  })

  it('ホームの外と相対パスはそのまま返す', () => {
    expect(shortPath('/tmp/problems')).toBe('/tmp/problems')
    expect(shortPath('/Users')).toBe('/Users')
    expect(shortPath('models/model.yaml')).toBe('models/model.yaml')
  })

  it('macOS の共有フォルダ (/Users/Shared) は縮めない', () => {
    expect(shortPath('/Users/Shared/data')).toBe('/Users/Shared/data')
  })

  it('空白を含む名前も 1 つの名前として扱う', () => {
    expect(shortPath('/Users/John Doe/x')).toBe('~/x')
    expect(shortPath('/home/runner/x')).toBe('~/x')
  })

  it('名前の形でホームを決めるので, ホームでない /home/datasets も縮む (限界)', () => {
    expect(shortPath('/home/datasets/x')).toBe('~/x')
  })
})
