import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { ApiContext, createApi } from '../api/client'
import type { PretrainedInfo } from '../api/client'
import type { Spec, UnitSpec } from './graph'
import { useLicenses } from './useLicenses'

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

/** /api/pretrained の応答を差し替えた API の下で描く */
function wrapperWith(pretrained: () => Promise<PretrainedInfo | null>) {
  const api = { ...createApi('/api'), pretrained }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return function Wrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={client}>
        <ApiContext.Provider value={api}>{children}</ApiContext.Provider>
      </QueryClientProvider>
    )
  }
}

const units = new Map([['hf.Model', { weights_params: ['name'] } as unknown as UnitSpec]]) as Map<
  string,
  UnitSpec
>

/** モデルの名前を name に書いた 1 つのノードだけの定義 */
function specWith(name: string): Spec {
  return {
    inputs: { x: { shape: [1, 3] } },
    nodes: { model1: { unit: 'hf.Model', inputs: { input: 'x' }, params: { name } } },
    outputs: { y: 'model1' },
  } as unknown as Spec
}

it('モデルの名前を 1 文字ずつ打っても, 落ち着いた後の 1 回だけ問い合わせる', async () => {
  const pretrained = vi.fn(() => Promise.resolve(null))
  const { rerender } = renderHook(({ spec }) => useLicenses(spec, units), {
    wrapper: wrapperWith(pretrained),
    initialProps: { spec: specWith('') },
  })
  // 初めの値の問い合わせ
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
  pretrained.mockClear()
  for (const name of ['b', 'be', 'ber', 'bert']) {
    rerender({ spec: specWith(name) })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })
  }
  expect(pretrained).not.toHaveBeenCalled()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(600)
  })
  expect(pretrained).toHaveBeenCalledTimes(1)
  expect(pretrained).toHaveBeenCalledWith('hf.Model', { name: 'bert' })
})
