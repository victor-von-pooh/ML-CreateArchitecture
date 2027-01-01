import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type { CarriedRead } from '../../lib/carried'
import { CarriedNote, MisfitNote } from './ProjectDialogs'

/** 引き継いだ定義を読んだ結果 (reason があれば引き継いでいないもの) */
function readOf(reason: string | null): CarriedRead {
  return {
    carried: { name: '前の月', spec: reason === null ? { nodes: {} } : null, reason },
    failure: null,
  }
}

describe('CarriedNote', () => {
  it('頼まれていない問題では何も出さない', () => {
    const { container } = render(
      <CarriedNote
        read={{ carried: null, failure: null }}
        opened={false}
        reason={null}
        onOpen={() => {}}
      />,
    )
    expect(container).toBeEmptyDOMElement()
  })

  it('引き継いだ定義を開いたら, 前の問題の名前と次にすることを出す', () => {
    render(<CarriedNote read={readOf(null)} opened reason={null} onOpen={() => {}} />)
    expect(screen.getByRole('region', { name: '前の問題で選んだモデル' })).toHaveTextContent('済み')
    expect(screen.getByRole('status')).toHaveTextContent(
      '前の問題「前の月」で選んだモデルの定義を開きました。',
    )
    expect(screen.queryByRole('button')).toBeNull()
  })

  it('開いていない定義は, 理由と開くボタンを出す', () => {
    const onOpen = vi.fn()
    render(
      <CarriedNote
        read={readOf(null)}
        opened={false}
        reason="今の定義があるので開いていません"
        onOpen={onOpen}
      />,
    )
    expect(screen.getByRole('status')).toHaveTextContent(
      '前の問題「前の月」で選んだモデルの定義があります。今の定義があるので開いていません。',
    )
    fireEvent.click(screen.getByRole('button', { name: '前の問題のモデルの定義を開く' }))
    expect(onOpen).toHaveBeenCalledTimes(1)
  })

  it('引き継いでいないか, 読めなければ, 理由だけを出す', () => {
    const { rerender } = render(
      <CarriedNote
        read={readOf('目的変数が前と違うためです。')}
        opened={false}
        reason={null}
        onOpen={() => {}}
      />,
    )
    expect(screen.getByRole('region')).toHaveTextContent('引き継ぎなし')
    expect(screen.getByRole('status')).toHaveTextContent(
      '前の問題「前の月」のモデルの定義は引き継いでいません。目的変数が前と違うためです。',
    )
    expect(screen.queryByRole('button')).toBeNull()
    rerender(
      <CarriedNote
        read={{ carried: null, failure: '確認できません。' }}
        opened={false}
        reason={null}
        onOpen={() => {}}
      />,
    )
    expect(screen.getByRole('status')).toHaveTextContent('確認できません。')
  })
})

describe('MisfitNote', () => {
  it('合わない所を並べ, 直すかテンプレートから始めるかを選べる', () => {
    const onFix = vi.fn()
    const onTemplate = vi.fn()
    const misfits = [{ id: 'norm', label: 'norm', text: '7 にしてください。' }]
    const { rerender } = render(
      <MisfitNote
        misfits={misfits}
        example="mlp"
        opening={false}
        onFix={onFix}
        onTemplate={onTemplate}
      />,
    )
    expect(screen.getByRole('listitem')).toHaveTextContent('norm: 7 にしてください。')
    fireEvent.click(screen.getByRole('button', { name: '「調整する」で直す' }))
    expect(onFix).toHaveBeenCalledWith('norm')
    fireEvent.click(screen.getByRole('button', { name: 'テンプレート mlp から始める' }))
    expect(onTemplate).toHaveBeenCalledTimes(1)
    // 役割に合うテンプレートが無ければ, 直すボタンだけ
    rerender(
      <MisfitNote
        misfits={misfits}
        example={null}
        opening={false}
        onFix={onFix}
        onTemplate={onTemplate}
      />,
    )
    expect(screen.getAllByRole('button')).toHaveLength(1)
  })

  it('画面を送る処理が Promise を返すブラウザーでも, 閉じるときに落ちない', () => {
    const scroll = vi.fn(() => Promise.resolve())
    // jsdom には無い処理なので, 直に置いて最後に外す
    Object.assign(HTMLElement.prototype, { scrollIntoView: scroll })
    const { unmount } = render(
      <MisfitNote
        misfits={[{ id: null, label: '', text: '全体のエラー。' }]}
        example={null}
        opening={false}
        onFix={() => {}}
        onTemplate={() => {}}
      />,
    )
    expect(scroll).toHaveBeenCalled()
    expect(unmount).not.toThrow()
    Reflect.deleteProperty(HTMLElement.prototype, 'scrollIntoView')
  })
})
