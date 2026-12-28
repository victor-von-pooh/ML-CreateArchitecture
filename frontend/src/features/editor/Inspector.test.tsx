import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type { Spec } from '../../lib/graph'
import { Inspector } from './Inspector'

// 複素数の波を受け取る定義 (データセットから読んだ入力と同じ形)
const SPEC: Spec = {
  format_version: 2,
  inputs: { x: { shape: [4, 1, 64], dtype: 'complex64' } },
  nodes: {},
  outputs: {},
}

/** 入力 x を選んだ状態で描く */
function renderInput(spec: Spec) {
  const onChange = vi.fn<(spec: Spec) => void>()
  render(
    <Inspector
      spec={spec}
      units={new Map()}
      check={undefined}
      selected="x"
      onChange={onChange}
      onSelect={vi.fn()}
      onDuplicate={vi.fn()}
    />,
  )
  return onChange
}

describe('入力の型', () => {
  it('複素数の入力の型を, 選んだ値として見せる', () => {
    renderInput(SPEC)
    expect(screen.getByLabelText(/dtype/)).toHaveValue('complex64')
  })

  it('実数の入力を, 複素数に選び直せる', () => {
    const real = { ...SPEC, inputs: { x: { shape: [4, 1, 64], dtype: 'float32' } } }
    const onChange = renderInput(real)
    fireEvent.change(screen.getByLabelText(/dtype/), { target: { value: 'complex64' } })
    expect(onChange).toHaveBeenLastCalledWith(SPEC)
  })
})
