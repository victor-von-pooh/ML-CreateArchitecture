import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { NoTemplateNote, TemplateNote } from './ProjectDialogs'

describe('TemplateNote', () => {
  it('開いたテンプレートは通知だけを出す', () => {
    render(
      <TemplateNote
        template={{ example: 'two_tower_retrieval', problem: '推薦', opened: true, reason: null }}
        opening={false}
        error={null}
        onOpen={() => {}}
      />,
    )
    expect(screen.getByRole('status')).toHaveTextContent(
      '問題 推薦 の役割に合うテンプレート two_tower_retrieval を開きました',
    )
    expect(screen.queryByRole('button')).toBeNull()
  })

  it('部品の一覧を畳んだときは, 開き方を添える', () => {
    const { rerender } = render(
      <TemplateNote
        template={{ example: 'cnn_classifier', problem: '仕分け', opened: true, reason: null }}
        folded
        opening={false}
        error={null}
        onOpen={() => {}}
      />,
    )
    expect(screen.getByText(/部品の一覧は畳みました/)).toHaveTextContent(
      '「部品の一覧を開く」で開きます',
    )
    // 開いていないテンプレートには添えない
    rerender(
      <TemplateNote
        template={{ example: 'cnn_classifier', problem: '仕分け', opened: false, reason: null }}
        folded
        opening={false}
        error={null}
        onOpen={() => {}}
      />,
    )
    expect(screen.queryByText(/部品の一覧は畳みました/)).toBeNull()
  })

  it('開いていないテンプレートは理由と「テンプレートを開く」を出す', () => {
    const onOpen = vi.fn()
    render(
      <TemplateNote
        template={{
          example: 'unet_segmentation',
          problem: null,
          opened: false,
          reason: '今の定義があるので開いていません',
        }}
        opening={false}
        error={null}
        onOpen={onOpen}
      />,
    )
    expect(screen.getByRole('status')).toHaveTextContent(
      '問題の役割に合うテンプレート unet_segmentation があります。今の定義があるので開いていません。',
    )
    fireEvent.click(screen.getByRole('button', { name: 'テンプレート unet_segmentation を開く' }))
    expect(onOpen).toHaveBeenCalledTimes(1)
  })

  it('理由の無い開いていないテンプレートは, そのまま開けることを出す', () => {
    render(
      <TemplateNote
        template={{ example: 'vae', problem: null, opened: false, reason: null }}
        opening={false}
        error={null}
        onOpen={() => {}}
      />,
    )
    expect(screen.getByRole('status')).toHaveTextContent(
      '問題の役割に合うテンプレート vae があります。今は新しく始める定義なので、押すとそのまま開きます。',
    )
  })

  it('読んでいる間は押し直せない', () => {
    render(
      <TemplateNote
        template={{ example: 'vae', problem: null, opened: false, reason: null }}
        opening
        error={null}
        onOpen={() => {}}
      />,
    )
    expect(screen.getByRole('button', { name: '開いています…' })).toBeDisabled()
  })
})

describe('NoTemplateNote', () => {
  it('テンプレートが無い理由を「選べません」の表示と一緒に出し, 開くボタンは出さない', () => {
    render(<NoTemplateNote note="次元の数が違うので、形に合うテンプレートがありません。" />)
    expect(screen.getByRole('region', { name: '役割に合うテンプレート' })).toHaveTextContent(
      '選べません',
    )
    expect(screen.getByRole('status')).toHaveTextContent(
      '次元の数が違うので、形に合うテンプレートがありません。',
    )
    expect(screen.queryByRole('button')).toBeNull()
  })
})
