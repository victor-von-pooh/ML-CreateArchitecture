import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import '@xyflow/react/dist/style.css'
import { useMemo, useState } from 'react'

import { App } from './App'
import { ApiContext, ApiError, createApi } from './api/client'
import { StageContext, type StageKey, type StageValue } from './lib/stage'
import { ThemeProvider } from './lib/theme'

/** モデルの作成・選定の段階の画面のルートの部品の props (ML-Studio と単独で同じ形) */
export interface StageAppProps {
  /** 画面のパスの頭 (例 `/model`). 単独では `""`. このアプリはパスを持たない 1 画面なので使わない */
  basename: string
  /** API の頭 (例 `/api/model`). 単独では `/api` */
  apiBase: string
  /** ML-Studio で選んだ問題の設定の識別子. null は選んでいない */
  project: string | null
  /** 「データセットとプロジェクト」で保存場所の別の問題の設定を選んだときに, その識別子で呼ぶ */
  onProjectChange: (project: string | null) => void
  /** 問題の設定の一覧が変わったときに呼ぶ (このアプリは一覧を変えないので呼ばない) */
  onProjectsChange: () => void
  /** ML-Studio に載せたか (アプリの名前とライトモードとダークモードの切り替えを出さず, ライトモードかダークモードかは読むだけにする) */
  embedded: boolean
  /**
   * 段階をまたいで移ってほしいときに呼ぶ (単独では無い). path はその段階の中の行き先 (段階の URL の後ろに
   * 付ける部分). ML-Studio が受け取らなければ段階の頭を開く
   */
  onStageChange?: (stage: StageKey, path?: string) => void
  /** 次の段階の行き先 (null は後ろに要る段階が無い. 単独では無い) */
  nextStage?: StageKey | null
  /** 段階の物が変わったとき (学習のプロジェクトに定義を保存した) に呼ぶ. 単独では何もしない */
  onProgressChange?: () => void
  /**
   * ML-Studio で選んだ段の名前 (段に分けた問題のときだけ). 全ての API の呼び出しで送り, サーバーが
   * その段の問題として読む. ML-Studio は段を替えると部品を作り直す. 単独では渡さない
   */
  part?: string | null
}

/** 何もしない関数 */
function noop(): void {}

/** 部品ごとの TanStack Query の client */
function makeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        refetchOnWindowFocus: false,
        // エラーの応答などのユーザー側のエラーは繰り返さない
        retry: (count, error) => !(error instanceof ApiError && error.status < 500) && count < 1,
      },
    },
  })
}

/**
 * モデルの作成・選定の段階の画面のルートの部品
 *
 * 自分の TanStack Query の client を持つ. パスを持たないのでルーターは持たない. 単独では
 * main.tsx が既定の値 (basename `""`, apiBase `/api`, project null, embedded false) で描く
 */
export function StageApp({
  apiBase,
  project,
  onProjectChange,
  embedded,
  onStageChange,
  nextStage,
  onProgressChange,
  part = null,
}: StageAppProps) {
  const [queryClient] = useState(makeQueryClient)
  const api = useMemo(() => createApi(apiBase, part), [apiBase, part])
  const stage = useMemo<StageValue>(
    () => ({
      project,
      onProjectChange,
      embedded,
      onStageChange,
      nextStage,
      onProgressChange: onProgressChange ?? noop,
      part,
    }),
    [project, onProjectChange, embedded, onStageChange, nextStage, onProgressChange, part],
  )
  return (
    <ThemeProvider readOnly={embedded}>
      <QueryClientProvider client={queryClient}>
        <ApiContext.Provider value={api}>
          <StageContext.Provider value={stage}>
            {/* 部品の範囲の目印 (ML-Studio の画面で押したキーを拾わないため. 箱は作らない) */}
            <div data-stage-root className="contents">
              <App />
            </div>
          </StageContext.Provider>
        </ApiContext.Provider>
      </QueryClientProvider>
    </ThemeProvider>
  )
}
