import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { UnusedInput } from '../../lib/issues'
import { UnusedInputs } from './UnusedInputs'

const PITCH: UnusedInput = {
  name: 'pitch',
  sub: null,
  connected: false,
  message: '入力 pitch は使われていません。',
}
const MASK: UnusedInput = {
  name: 'mask',
  sub: 'enc',
  connected: true,
  message: '部分モデル enc: 入力 mask からつないだノードが、出力に届きません。',
}

afterEach(cleanup)

describe('UnusedInputs', () => {
  it('どこにもつないでいない入力は, 予測に使われないことと, op.Concat でのつなぎ方を出す', () => {
    render(<UnusedInputs inputs={[PITCH]} onPick={vi.fn()} />)
    const note = screen.getByRole('note', { name: '使われていない入力' })
    expect(note).toHaveTextContent(
      '入力 pitch は使われていません。このまま学習すると、pitch の値は予測に使われません。',
    )
    expect(note).toHaveTextContent(/pitch を使うなら、.*部品 op\.Concat を置いて今の特徴と並べ/)
    expect(note).toHaveTextContent('わざと使わないなら、このままで構いません。')
    expect(note).not.toHaveTextContent('出力まで、線が続くように')
  })

  it('つないだ先が出力に届かない入力は, 出力までつなぐことを出す', () => {
    render(<UnusedInputs inputs={[MASK]} onPick={vi.fn()} />)
    const note = screen.getByRole('note', { name: '使われていない入力' })
    expect(note).toHaveTextContent(
      'sub.enc の mask を使うなら、つないだ部品から出力まで、線が続くようにつなぎます。',
    )
    expect(note).not.toHaveTextContent('op.Concat')
  })

  it('2 つ以上あれば 1 つの注意にまとめ, 押した入力を選ぶ', () => {
    const onPick = vi.fn()
    render(<UnusedInputs inputs={[PITCH, MASK]} onPick={onPick} />)
    const note = screen.getByRole('note', { name: '使われていない入力' })
    expect(note).toHaveTextContent(
      'このまま学習すると、pitch、sub.enc の mask の値は予測に使われません。',
    )
    fireEvent.click(
      within(note).getByRole('button', { name: 'sub.enc の mask をキャンバスで選ぶ' }),
    )
    expect(onPick).toHaveBeenLastCalledWith(MASK)
    fireEvent.click(within(note).getByRole('button', { name: 'pitch をキャンバスで選ぶ' }))
    expect(onPick).toHaveBeenLastCalledWith(PITCH)
  })

  it('保存の間は選べず, 使っていない入力が無ければ何も出さない', () => {
    const { rerender, container } = render(
      <UnusedInputs inputs={[PITCH]} disabled onPick={vi.fn()} />,
    )
    expect(screen.getByRole('button', { name: 'pitch をキャンバスで選ぶ' })).toBeDisabled()
    rerender(<UnusedInputs inputs={[]} onPick={vi.fn()} />)
    expect(container).toBeEmptyDOMElement()
  })
})
