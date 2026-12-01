import { describe, expect, it } from 'vitest'

import { pathDialog } from './urlDialog'

describe('pathDialog', () => {
  it('次の操作の行き先の dialog=project だけを読む', () => {
    expect(pathDialog('/?dialog=project')).toBe('project')
    expect(pathDialog('/model?x=1&dialog=project#top')).toBe('project')
    expect(pathDialog('/?dialog=other')).toBeNull()
    expect(pathDialog('/')).toBeNull()
    expect(pathDialog(null)).toBeNull()
    expect(pathDialog(undefined)).toBeNull()
  })
})
