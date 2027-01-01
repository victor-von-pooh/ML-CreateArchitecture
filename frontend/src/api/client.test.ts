import { afterEach, describe, expect, it, vi } from 'vitest'

import { FETCH_FAILED_TEXT } from '../components/common-utils'
import { ApiError, contractDetail, createApi, request } from './client'

/** fetch を, 決まった状態と JSON の中身を返すものに差し替える */
function mockFetch(status: number, body: unknown) {
  vi.stubGlobal(
    'fetch',
    vi.fn(() =>
      Promise.resolve(new Response(JSON.stringify(body), { status, statusText: 'Conflict' })),
    ),
  )
}

/** request が投げた例外を返す */
async function caught(): Promise<unknown> {
  try {
    await request('/api/project/model', { method: 'PUT' })
  } catch (error) {
    return error
  }
  throw new Error('例外が投げられませんでした')
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('readError と contractDetail', () => {
  it('文の detail はその文で, 中身が無い', async () => {
    mockFetch(409, { detail: '/p/models/model.yaml が既にあります' })
    const error = await caught()
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).message).toBe('/p/models/model.yaml が既にあります')
    expect((error as ApiError).detail).toBeNull()
    expect(contractDetail(error)).toBeNull()
  })

  it('骨組みの約束の detail は, 文と直す場所と通知を返す', async () => {
    mockFetch(409, {
      detail: {
        message: '合わない所が 2 件あります',
        findings: [
          {
            level: 'error',
            id: 'inputs.x',
            message: '入力 x の最後の次元の大きさを 3 にしてください',
          },
          { id: 5 },
        ],
        notes: ['確かめていません'],
        widths: { features: 3 },
      },
    })
    const error = await caught()
    expect((error as ApiError).message).toBe('合わない所が 2 件あります')
    expect(contractDetail(error)).toEqual({
      message: '合わない所が 2 件あります',
      findings: [
        {
          level: 'error',
          id: 'inputs.x',
          message: '入力 x の最後の次元の大きさを 3 にしてください',
        },
        // 崩れた項目も文字にして出す
        { level: 'error', id: '5', message: '' },
      ],
      notes: ['確かめていません'],
      kind: 'contract',
    })
  })

  it('データセットと形が合わない所と学習済みのモデルの前処理と違う所は, 種類を返す', async () => {
    mockFetch(409, {
      detail: { message: '形が合いません', kind: 'dataset', findings: [], notes: [] },
    })
    expect(contractDetail(await caught())?.kind).toBe('dataset')
    mockFetch(409, {
      detail: { message: '前処理と違います', kind: 'pretrained', findings: [], notes: [] },
    })
    expect(contractDetail(await caught())?.kind).toBe('pretrained')
  })

  it('入力の検証のエラーは欄ごとに 1 行で, 409 でなければ約束の detail としない', async () => {
    mockFetch(422, {
      detail: [
        { loc: ['body', 'spec', 'nodes'], msg: 'Field required' },
        { loc: ['query', 'path'], msg: 'bad' },
      ],
    })
    const error = await caught()
    expect((error as ApiError).message).toBe('spec.nodes: Field required\npath: bad')
    expect(contractDetail(error)).toBeNull()
    mockFetch(422, { detail: { message: '断りました', findings: [] } })
    expect(contractDetail(await caught())).toBeNull()
  })

  it('既定の 404 はエンドポイントのエラーで, JSON でない本文は状態の番号と文', async () => {
    mockFetch(404, { detail: 'Not Found' })
    expect(((await caught()) as ApiError).message).toBe(
      'API のエンドポイントが見つかりません (404)',
    )
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.resolve(new Response('oops', { status: 404, statusText: 'Not Found' }))),
    )
    expect(((await caught()) as ApiError).message).toBe('404 Not Found')
  })

  it('JSON でない 500 以上の応答は日本語の文で, 接続できないときも日本語の文にする', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(() =>
        Promise.resolve(new Response('oops', { status: 502, statusText: 'Bad Gateway' })),
      ),
    )
    expect(((await caught()) as ApiError).message).toBe(
      'サーバーから読めない応答が返りました (ステータスコード 502)。' +
        'サーバーを起動した端末に出ているログを確認してください。',
    )
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.reject(new TypeError('Failed to fetch'))),
    )
    expect(((await caught()) as Error).message).toBe(FETCH_FAILED_TEXT)
  })
})

it('段を選んでいれば, 全ての呼び出しに段の名前をヘッダーで送る', async () => {
  const fetchMock = vi.fn(async () => Response.json([]))
  vi.stubGlobal('fetch', fetchMock)
  await createApi('/api/model', '天気').listUnits()
  await createApi('/api/model').listUnits()
  const headers = (call: unknown[]) => (call[1] as RequestInit).headers as Record<string, string>
  expect(headers(fetchMock.mock.calls[0] as unknown[])['x-ml-part']).toBe(
    encodeURIComponent('天気'),
  )
  expect(headers(fetchMock.mock.calls[1] as unknown[])['x-ml-part']).toBeUndefined()
  vi.unstubAllGlobals()
})
