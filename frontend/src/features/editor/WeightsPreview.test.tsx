import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactElement } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { ApiContext, createApi } from '../../api/client'
import type { Names, PretrainedInfo } from '../../api/client'
import type { UnitSpec } from '../../lib/graph'
import { ExampleWeights, WeightsPreview } from './WeightsPreview'

// torchvision の重みの情報 (ライセンスは読めない. 大きさとパラメータ数と文書のページはある)
const tvInfo = (name: string): PretrainedInfo => ({
  unit: 'tv.Model',
  library: 'torchvision',
  model: name,
  hub_id: null,
  revision: null,
  pinned_revision: null,
  license: null,
  licenses: [],
  confirmed: false,
  status: 'unknown',
  redistributable: false,
  gated: false,
  alert: true,
  message: 'torchvision の重みにはライセンスの情報がありません。',
  source: '読めなかった',
  url: `https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.${name}.html`,
  author: null,
  attribution: '',
  credit: null,
  size_bytes: 46_830_571,
  num_params: 11_689_512,
  unknown_reason: 'no_metadata',
  basis: 'source',
})

const NAMES: Names = {
  tasks: {},
  entries: {},
  kinds: {},
  steps: {},
  licenses: { unknown: '商用で使えるか分からない' },
  states: {},
  args: {},
}

/** /api/pretrained を差し替えた API の下で描く (重みを読む引数が無ければ null を返す) */
function renderWith(ui: ReactElement) {
  const pretrained = vi.fn((_unit: string, params: Record<string, unknown>) =>
    Promise.resolve(params.weights ? tvInfo(String(params.name)) : null),
  )
  const api = { ...createApi('/api'), names: () => Promise.resolve(NAMES), pretrained }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api}>{ui}</ApiContext.Provider>
    </QueryClientProvider>,
  )
  return pretrained
}

const TV_UNIT = {
  name: 'tv.Model',
  category: 'tv_models',
  source: 'torchvision',
  description: '',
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
      suggestions: ['resnet18', 'vit_b_16'],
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
  extra_params: true,
  available: true,
  reason: '',
  weights_params: ['weights'],
} as UnitSpec

describe('WeightsPreview', () => {
  it('読む重みを書くと, 置く前にライセンス, 大きさ, パラメータ数が出て, その値のまま置ける', async () => {
    const onPlace = vi.fn()
    const pretrained = renderWith(<WeightsPreview unit={TV_UNIT} onPlace={onPlace} />)
    const panel = screen.getByRole('region', { name: 'tv.Model の学習済みの重み' })
    // 重みを書く前は読まないと出す
    expect(
      await within(panel).findByText('今の引数では学習済みの重みを読みません。'),
    ).toBeInTheDocument()
    fireEvent.change(within(panel).getByLabelText('name'), { target: { value: 'resnet18' } })
    fireEvent.change(within(panel).getByLabelText('weights'), {
      target: { value: 'IMAGENET1K_V1' },
    })
    expect(await within(panel).findByText('分からない', {}, { timeout: 3000 })).toBeInTheDocument()
    expect(within(panel).getByText('パラメータ数').nextElementSibling).toHaveTextContent('11.69M')
    expect(within(panel).getByText('重みの大きさ').nextElementSibling).toHaveTextContent('45 MB')
    expect(within(panel).getByRole('link')).toHaveTextContent('torchvision の文書のページ')
    expect(pretrained).toHaveBeenLastCalledWith('tv.Model', {
      name: 'resnet18',
      weights: 'IMAGENET1K_V1',
    })
    fireEvent.click(within(panel).getByRole('button', { name: 'この重みで置く' }))
    expect(onPlace).toHaveBeenCalledWith({ name: 'resnet18', weights: 'IMAGENET1K_V1' })
  })
})

describe('ExampleWeights', () => {
  it('例の重みを読むノードごとに, 開く前にライセンスと大きさを出す', async () => {
    const pretrained = renderWith(
      <ExampleWeights
        weights={[
          {
            node: 'backbone',
            unit: 'tv.Model',
            params: { name: 'resnet18', weights: 'IMAGENET1K_V1' },
          },
        ]}
      />,
    )
    const section = screen.getByRole('region', { name: 'backbone の学習済みの重み' })
    await waitFor(
      () =>
        expect(within(section).getByText('ライセンス').nextElementSibling).toHaveTextContent(
          '分からない',
        ),
      { timeout: 3000 },
    )
    expect(
      within(section).getByText('微調整したモデルは、元の重みのライセンスを引き継ぎます。'),
    ).toBeInTheDocument()
    expect(pretrained).toHaveBeenCalledWith('tv.Model', {
      name: 'resnet18',
      weights: 'IMAGENET1K_V1',
    })
  })

  it('重みを読むノードの無い例には何も出さない', () => {
    renderWith(<ExampleWeights weights={[]} />)
    expect(screen.queryByRole('region')).toBeNull()
  })
})
