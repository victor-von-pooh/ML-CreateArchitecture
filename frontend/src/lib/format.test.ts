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
})
