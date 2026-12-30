import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render as baseRender, screen } from '@testing-library/react'
import type { ReactElement } from 'react'
import { describe, expect, it } from 'vitest'

import { ApiContext, createApi } from '../../api/client'
import type { Names, PretrainedInfo } from '../../api/client'
import { WeightsError } from './NodeState'
import { LicenseCard } from './PretrainedLicense'

// 配布元から読めたライセンスの情報 (値だけを変える)
const info = (extra: Partial<PretrainedInfo> = {}): PretrainedInfo => ({
  unit: 'hf.AutoModel',
  library: 'huggingface',
  model: 'org/model',
  hub_id: 'org/model',
  revision: 'main',
  pinned_revision: 'a'.repeat(40),
  license: 'apache-2.0',
  licenses: ['apache-2.0'],
  confirmed: true,
  status: 'commercial',
  redistributable: true,
  gated: false,
  alert: false,
  message: 'ライセンス: apache-2.0 (商用で使える)',
  source: 'Hugging Face のモデルの説明から読んだ (org/model)',
  url: 'https://huggingface.co/org/model',
  author: 'org',
  attribution: 'ライセンスの文と著作権の表示を添える',
  credit:
    'org の org/model (リビジョン aaaaaaaaaaaa), https://huggingface.co/org/model, ライセンス apache-2.0',
  size_bytes: 440 * 1024 * 1024,
  unknown_reason: null,
  basis: 'source',
  ...extra,
})

// ML-ModelControl の LICENSE_STATUS_NAMES と同じ名前 (/api/names の licenses)
const LICENSE_NAMES = {
  commercial: '商用で使える',
  noncommercial: '商用で使えない',
  unknown: '商用で使えるか分からない',
}

/** /api/names の応答を差し替えた API の下で描く (licenses を渡さなければ名前の表は空) */
function render(ui: ReactElement, licenses: Record<string, string> = LICENSE_NAMES) {
  const names: Names = {
    tasks: {},
    entries: {},
    kinds: {},
    steps: {},
    licenses,
    states: {},
    args: {},
  }
  const api = { ...createApi('/api'), names: () => Promise.resolve(names) }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return baseRender(
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api}>{ui}</ApiContext.Provider>
    </QueryClientProvider>,
  )
}

describe('LicenseCard', () => {
  it('分類の名前は ML-ModelControl の表 (/api/names の licenses) から引き, 商用で使えないものは警告にする', async () => {
    render(<LicenseCard info={info()} />)
    expect(await screen.findByText('商用で使える')).toBeInTheDocument()
    render(<LicenseCard info={info({ status: 'noncommercial', alert: true })} />)
    expect(await screen.findByText('警告: 商用で使えない')).toBeInTheDocument()
    // 知らない分類は分からないものとして出す
    render(<LicenseCard info={info({ status: 'other', alert: true })} />)
    expect(await screen.findByText('警告: 商用で使えるか分からない')).toBeInTheDocument()
  })

  it('名前の表が空なら, 分類の値をそのまま出す', async () => {
    render(<LicenseCard info={info({ status: 'unknown', alert: true })} />, {})
    expect(await screen.findByText('警告: unknown')).toBeInTheDocument()
  })

  it('表示の義務, 出どころの表記, 重みの大きさを出す', () => {
    render(<LicenseCard info={info()} />)
    expect(screen.getByText('表示の義務').nextElementSibling).toHaveTextContent(
      'ライセンスの文と著作権の表示を添える',
    )
    expect(screen.getByText('出どころの表記').nextElementSibling).toHaveTextContent(
      /^org の org\/model/,
    )
    expect(screen.getByText('重みの大きさ').nextElementSibling).toHaveTextContent('440 MB')
  })

  it('値の無いものは出さない', () => {
    render(<LicenseCard info={info({ attribution: '', credit: null, size_bytes: null })} />)
    expect(screen.queryByText('表示の義務')).toBeNull()
    expect(screen.queryByText('出どころの表記')).toBeNull()
    expect(screen.queryByText('重みの大きさ')).toBeNull()
  })

  it('読めない大きさ (負の値) は出さない', () => {
    render(<LicenseCard info={info({ size_bytes: -1 })} />)
    expect(screen.queryByText('重みの大きさ')).toBeNull()
  })
})

describe('LicenseCard の選ぶ前に見る値', () => {
  it('ライセンス, パラメータ数, 微調整したモデルが引き継ぐことを出す', () => {
    render(<LicenseCard info={info({ num_params: 11_689_512 })} />)
    expect(screen.getByText('ライセンス').nextElementSibling).toHaveTextContent('apache-2.0')
    const count = screen.getByText('パラメータ数').nextElementSibling
    expect(count).toHaveTextContent('11.69M')
    expect(count).toHaveAttribute('title', '11,689,512 個')
    expect(
      screen.getByText('微調整したモデルは、元の重みのライセンスを引き継ぎます。'),
    ).toBeInTheDocument()
  })

  it('読めなかったライセンスは言い切らずに「分からない」と出し, パラメータ数が無ければ行を出さない', () => {
    render(
      <LicenseCard
        info={info({
          license: null,
          licenses: [],
          status: 'unknown',
          alert: true,
          num_params: null,
        })}
      />,
    )
    expect(screen.getByText('ライセンス').nextElementSibling).toHaveTextContent('分からない')
    expect(screen.queryByText('パラメータ数')).toBeNull()
  })

  it('torchvision のリンクは文書のページ, 他は配布元のページと書く', () => {
    const { unmount } = render(
      <LicenseCard
        info={info({
          library: 'torchvision',
          url: 'https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html',
        })}
      />,
    )
    expect(screen.getByRole('link')).toHaveTextContent('torchvision の文書のページ')
    expect(screen.getByRole('link')).not.toHaveTextContent('配布元')
    unmount()
    render(<LicenseCard info={info()} />)
    expect(screen.getByRole('link')).toHaveTextContent('配布元のページ')
  })

  it('compact では置く前に見る値だけを出す', () => {
    render(<LicenseCard info={info({ num_params: 110_000_000 })} compact />)
    for (const label of ['ライセンス', 'モデル', '重みの大きさ', 'パラメータ数']) {
      expect(screen.getByText(label)).toBeInTheDocument()
    }
    for (const label of [
      'どこから',
      '読んだバージョン',
      '推論パッケージ',
      '表示の義務',
      '出どころの表記',
    ]) {
      expect(screen.queryByText(label)).toBeNull()
    }
    expect(screen.getByRole('link')).toHaveTextContent('配布元のページ')
  })

  it('compact では説明の頭の「ライセンス: …。」を出さず, 理由と次にすることだけを出す', () => {
    const message =
      'ライセンス: 不明 (商用で使えるか分からない)。ライブラリの重みに、機械で読めるライセンスの情報が無い。'
    const unknown = { license: null, licenses: [], status: 'unknown', alert: true, message }
    const { unmount } = render(<LicenseCard info={info(unknown)} compact />)
    const card = screen.getByRole('status')
    expect(card).not.toHaveTextContent('ライセンス: 不明')
    expect(card).toHaveTextContent('ライブラリの重みに、機械で読めるライセンスの情報が無い。')
    unmount()
    // 理由の無いものは説明の行ごと出さない. 詳細の欄 (compact でない) は説明をそのまま出す
    const known = { message: 'ライセンス: apache-2.0 (商用で使える)。' }
    const { unmount: unmountKnown } = render(<LicenseCard info={info(known)} compact />)
    expect(screen.queryByText(/^ライセンス: apache-2\.0/)).toBeNull()
    unmountKnown()
    render(<LicenseCard info={info(unknown)} />)
    expect(screen.getByRole('status')).toHaveTextContent('ライセンス: 不明')
  })
})

describe('LicenseCard の分類の元', () => {
  it('使う人の記載による分類は印を付けて枠を破線にする', async () => {
    render(<LicenseCard info={info({ basis: 'user', confirmed: false, redistributable: false })} />)
    expect(await screen.findByText('使う人の記載による')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveAttribute('data-basis', 'user')
    expect(screen.getByRole('status')).toHaveClass('border-dashed')
  })

  it('ライセンスを書いていない手元のファイルの重みには印を付けない', async () => {
    render(
      <LicenseCard
        info={info({
          basis: 'user',
          licenses: [],
          license: null,
          status: 'unknown',
          unknown_reason: 'local_file',
          confirmed: false,
          redistributable: false,
          alert: true,
        })}
      />,
    )
    expect(await screen.findByText('警告: 商用で使えるか分からない')).toBeInTheDocument()
    expect(screen.queryByText('使う人の記載による')).not.toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveAttribute('data-basis', 'source')
    expect(screen.getByRole('status')).not.toHaveClass('border-dashed')
  })

  it('配布元の記載による分類には印を付けない', async () => {
    render(<LicenseCard info={info()} />)
    expect(await screen.findByText('商用で使える')).toBeInTheDocument()
    expect(screen.queryByText('使う人の記載による')).not.toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveAttribute('data-basis', 'source')
    expect(screen.getByRole('status')).not.toHaveClass('border-dashed')
  })
})

describe('WeightsError', () => {
  it('申請制の重みは, エラーの文と配布元のページへの案内を出す', () => {
    render(
      <WeightsError
        result={{
          ok: false,
          reports: [],
          error: 'ノード bert の部品を作れません: 申請制の重みを読めません: …',
          gated: {
            reason: 'not_granted',
            hub_id: 'org/gated',
            url: 'https://huggingface.co/org/gated',
          },
        }}
      />,
    )
    expect(screen.getByRole('alert')).toHaveTextContent(/^ノード bert の部品を作れません/)
    expect(screen.getByRole('link', { name: /配布元のページで申請する/ })).toHaveAttribute(
      'href',
      'https://huggingface.co/org/gated',
    )
  })

  // 申請制のエラーの結果 (理由と配布元のページだけを変える)
  const gatedResult = (reason: string, url: string | null) => ({
    ok: false,
    reports: [],
    error: '申請制の重みを読めません',
    gated: { reason, hub_id: 'org/gated', url },
  })

  it('リンクの文を理由ごとに変える', () => {
    const { rerender } = render(
      <WeightsError result={gatedResult('no_token', 'https://huggingface.co/org/gated')} />,
    )
    expect(screen.getByRole('link')).toHaveTextContent('配布元のページで申請する')
    rerender(
      <WeightsError result={gatedResult('invalid_token', 'https://huggingface.co/org/gated')} />,
    )
    expect(screen.getByRole('link')).toHaveTextContent('配布元のページを開く')
    expect(screen.getByRole('link')).not.toHaveTextContent('申請')
  })

  it('https で始まらない配布元のページはリンクにしない', () => {
    const { rerender } = render(
      <WeightsError result={gatedResult('not_granted', 'javascript:alert(1)')} />,
    )
    expect(screen.queryByRole('link')).toBeNull()
    rerender(<WeightsError result={gatedResult('not_granted', 'http://hub.local/org/gated')} />)
    expect(screen.queryByRole('link')).toBeNull()
    rerender(<WeightsError result={gatedResult('not_granted', null)} />)
    expect(screen.queryByRole('link')).toBeNull()
    expect(screen.getByRole('alert')).toHaveTextContent('申請制の重みを読めません')
  })

  it('申請制でないエラーは文だけを出す', () => {
    render(
      <WeightsError result={{ ok: false, reports: [], error: 'RuntimeError: 壊れたファイル' }} />,
    )
    expect(screen.getByRole('alert')).toHaveTextContent('RuntimeError: 壊れたファイル')
    expect(screen.queryByRole('link')).toBeNull()
  })
})
