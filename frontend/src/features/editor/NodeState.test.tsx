import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render as baseRender, screen } from '@testing-library/react'
import type { ReactElement } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { ApiContext, createApi } from '../../api/client'
import type { Names, WeightsResult } from '../../api/client'
import type { Spec } from '../../lib/graph'
import { NodeState } from './NodeState'

// 手元のファイルの重みを読むノードが 1 つの定義
const SPEC: Spec = {
  format_version: 2,
  inputs: { x: { shape: [3] } },
  nodes: {
    fc: {
      unit: 'nn.Linear',
      params: { in_features: 3, out_features: 2 },
      inputs: 'x',
      weights: { path: 'weights/base.pt' },
    },
  },
  outputs: { y: 'fc' },
}

// ML-ModelControl の LICENSE_STATUS_NAMES と同じ名前 (/api/names の licenses)
const NAMES: Names = {
  tasks: {},
  entries: {},
  kinds: {},
  steps: {},
  licenses: {
    commercial: '商用で使える',
    noncommercial: '商用で使えない',
    unknown: '商用で使えるか分からない',
  },
  states: {},
  args: {},
}

/** /api/names の応答を差し替えた API の下で描く */
function render(ui: ReactElement) {
  const api = { ...createApi('/api'), names: () => Promise.resolve(NAMES) }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return baseRender(
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api}>{ui}</ApiContext.Provider>
    </QueryClientProvider>,
  )
}

/** ライセンスの欄に打って欄を離れる */
function typeLicense(text: string) {
  const input = screen.getByLabelText('ライセンス (license、省略可)')
  fireEvent.change(input, { target: { value: text } })
  fireEvent.blur(input)
}

describe('手元のファイルの重みのライセンス', () => {
  it('書いたライセンスを定義に残し, 保存して開き直すと同じ値が欄に出る', () => {
    const onChange = vi.fn<(spec: Spec) => void>()
    const { unmount } = render(
      <NodeState spec={SPEC} name="fc" node={SPEC.nodes.fc!} onChange={onChange} />,
    )
    typeLicense(' apache-2.0 ')
    const saved = onChange.mock.calls.at(-1)![0]
    expect(saved.nodes.fc!.weights).toEqual({ path: 'weights/base.pt', license: 'apache-2.0' })
    unmount()

    // 保存した定義を読み直したもの (JSON を通して元の値から切り離す) で開き直す
    const reopened = JSON.parse(JSON.stringify(saved)) as Spec
    render(<NodeState spec={reopened} name="fc" node={reopened.nodes.fc!} onChange={() => {}} />)
    expect(screen.getByLabelText('ライセンス (license、省略可)')).toHaveValue('apache-2.0')
    expect(screen.getByText(/配布元で確認したライセンスの識別子を書きます。/)).toBeInTheDocument()
  })

  it('空にするとキーごと外し, カンマと空白だけの値はエラーにして反映しない', () => {
    const spec: Spec = {
      ...SPEC,
      nodes: { fc: { ...SPEC.nodes.fc!, weights: { path: 'weights/base.pt', license: 'mit' } } },
    }
    const onChange = vi.fn<(spec: Spec) => void>()
    render(<NodeState spec={spec} name="fc" node={spec.nodes.fc!} onChange={onChange} />)
    typeLicense(' , ')
    expect(onChange).not.toHaveBeenCalled()
    expect(
      screen.getByText(
        'カンマと空白だけではライセンスの識別子になりません。apache-2.0 のように書いてください。',
      ),
    ).toBeVisible()
    typeLicense('')
    expect(onChange.mock.calls.at(-1)![0].nodes.fc!.weights).toEqual({ path: 'weights/base.pt' })
  })

  it('Hugging Face のリポジトリと学習済みの部品には, ライセンスの欄を出さない', () => {
    const spec: Spec = {
      ...SPEC,
      nodes: { fc: { ...SPEC.nodes.fc!, weights: { hub: 'org/model', file: 'model.bin' } } },
    }
    render(<NodeState spec={spec} name="fc" node={spec.nodes.fc!} onChange={() => {}} />)
    expect(screen.queryByLabelText('ライセンス (license、省略可)')).not.toBeInTheDocument()
  })

  it('読んだ報告に, 書いたライセンスと分類が「使う人の記載による」と出る', async () => {
    const message =
      'ライセンス: apache-2.0 (商用で使える)。使う人の記載による分類で、配布元の記載とは照合していない。'
    const result: WeightsResult = {
      ok: true,
      error: null,
      gated: null,
      reports: [
        {
          node: 'fc',
          source: 'ファイル weights/base.pt',
          strict: true,
          loaded: 2,
          mismatched: 0,
          new: 0,
          unused: 0,
          mismatched_keys: [],
          new_keys: [],
          unused_keys: [],
          warnings: [],
          license: {
            unit: null,
            library: 'file',
            model: 'weights/base.pt',
            hub_id: null,
            revision: null,
            pinned_revision: null,
            license: 'apache-2.0',
            licenses: ['apache-2.0'],
            confirmed: false,
            status: 'commercial',
            redistributable: false,
            gated: false,
            alert: false,
            message,
            source: '使う人が定義に書いた (手元のファイルで、配布元の記載とは照合していない)',
            url: null,
            author: null,
            attribution: 'ライセンスの文と著作権の表示を添える',
            credit: null,
            size_bytes: null,
            unknown_reason: null,
            basis: 'user',
          },
        },
      ],
    }
    const spec: Spec = {
      ...SPEC,
      nodes: {
        fc: { ...SPEC.nodes.fc!, weights: { path: 'weights/base.pt', license: 'apache-2.0' } },
      },
    }
    render(
      <NodeState
        spec={spec}
        name="fc"
        node={spec.nodes.fc!}
        onChange={() => {}}
        onReadWeights={() => Promise.resolve(result)}
      />,
    )
    fireEvent.click(screen.getByRole('button', { name: '重みを読んで確認する' }))
    expect(await screen.findByText('使う人の記載による')).toBeInTheDocument()
    expect(await screen.findByText('商用で使える')).toBeInTheDocument()
    expect(screen.getByText(message)).toBeInTheDocument()
    expect(screen.getByText(message).closest('[data-basis]')).toHaveAttribute('data-basis', 'user')
  })
})
