import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { ApiContext, createApi } from '../../api/client'
import type { UnitSpec } from '../../lib/graph'
import { Palette } from './Palette'

// 部品 (名前, 使えるか, 重みを読む引数だけを変える)
const unit = (name: string, extra: Partial<UnitSpec> = {}): UnitSpec => ({
  name,
  category: 'models',
  source: 'torchvision',
  description: `${name} の説明`,
  params: [
    {
      name: 'name',
      kind: 'str',
      default: null,
      required: true,
      description: 'モデルの名前',
      minimum: null,
      maximum: null,
      choices: null,
    },
    {
      name: 'weights',
      kind: 'str',
      default: null,
      required: false,
      description: '学習済みの重み',
      minimum: null,
      maximum: null,
      choices: null,
    },
  ],
  inputs: [],
  outputs: [],
  forward_params: [],
  extra_params: false,
  available: true,
  reason: '',
  weights_params: ['weights'],
  ...extra,
})

function renderPalette(units: UnitSpec[], onAddWith = vi.fn()) {
  const api = { ...createApi('/api'), pretrained: () => Promise.resolve(null) }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api}>
        <Palette units={units} onAdd={vi.fn()} onAddWith={onAddWith} />
      </ApiContext.Provider>
    </QueryClientProvider>,
  )
  return onAddWith
}

describe('Palette の学習済みの重みの確認', () => {
  it('重みを読む使える部品だけに確認のボタンを出し, 開いた欄で書いた値のまま置く', () => {
    const onAddWith = renderPalette([
      unit('tv.Model'),
      unit('tv.Other', { available: false, reason: '入っていない' }),
      unit('nn.Linear', { weights_params: [] }),
    ])
    // 出どころのまとまりは畳んであるので, 説明で探して開く
    fireEvent.change(screen.getByLabelText('部品を探す'), { target: { value: '説明' } })
    expect(screen.getByRole('button', { name: /nn\.Linear/ })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'tv.Other の学習済みの重みを確認する' })).toBeNull()
    expect(
      screen.queryByRole('button', { name: 'nn.Linear の学習済みの重みを確認する' }),
    ).toBeNull()
    const toggle = screen.getByRole('button', { name: 'tv.Model の学習済みの重みを確認する' })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    fireEvent.change(screen.getByLabelText('name'), { target: { value: 'resnet18' } })
    fireEvent.change(screen.getByLabelText('weights'), { target: { value: 'DEFAULT' } })
    fireEvent.click(screen.getByRole('button', { name: 'この重みで置く' }))
    expect(onAddWith).toHaveBeenCalledWith(expect.objectContaining({ name: 'tv.Model' }), {
      name: 'resnet18',
      weights: 'DEFAULT',
    })
    // 置いたら欄を閉じる
    expect(screen.queryByRole('region', { name: 'tv.Model の学習済みの重み' })).toBeNull()
  })
})

describe('Palette の使えない部品', () => {
  const missing = 'timm がインストールされていません (pip install -e ".[timm]")。'
  const command = 'timm がインストールされていません (make setup EXTRAS="project timm")。'

  it('ライブラリが入っていないまとまりは, 入れ方を見出しの下に 1 回だけ出し, 部品の行には説明を出す', () => {
    const off = { source: 'timm', available: false, reason: missing }
    renderPalette([unit('timm.Model', off), unit('timm.Features', off)])
    // まとまりを開くまでは出さない
    expect(screen.queryByText(command)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /^timm/ }))
    expect(screen.getAllByText(command)).toHaveLength(1)
    // 切らずに折り返して, 入れ方を最後まで読めるようにする
    expect(screen.getByText(command)).not.toHaveClass('truncate')
    const row = screen.getByRole('button', { name: /timm\.Model/ })
    expect(row).toBeDisabled()
    expect(row).toHaveTextContent('timm.Model の説明')
    expect(row).toHaveAttribute('title', command)
  })

  it('一部の部品だけが使えないまとまりは, 理由をその部品の行に出す', () => {
    renderPalette([
      unit('timm.Model', { source: 'timm', weights_params: [] }),
      unit('timm.Features', { source: 'timm', available: false, reason: missing }),
    ])
    fireEvent.click(screen.getByRole('button', { name: /^timm/ }))
    expect(screen.getByRole('button', { name: /timm\.Model/ })).toHaveTextContent(
      'timm.Model の説明',
    )
    const row = screen.getByRole('button', { name: /timm\.Features/ })
    expect(row).toHaveTextContent(command)
    expect(screen.getByText(command)).not.toHaveClass('truncate')
  })
})
