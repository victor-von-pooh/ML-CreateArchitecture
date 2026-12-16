import { createContext, useContext } from 'react'

import names from '../components/stage-names.json' with { type: 'json' }

/** 段階の鍵 (ML-Studio の段階の並びと同じ) */
export type StageKey = 'problem' | 'data' | 'model' | 'train' | 'infer'

/** 段階の名前. 正は ML-Studio の parts/stage-names.json で, components/stage-names.json はそのコピー */
export const STAGE_NAMES: Record<StageKey, string> = names.stages

/** 段階の状態の名前. 正は ML-Studio の parts/stage-names.json の states */
export const STATE_NAMES = names.states

/** この段階の名前 (画面の見出し h1 にする) */
export const STAGE_NAME = STAGE_NAMES.model

/** 見出しの下の 1 行の説明 (この段階ですること) */
export const STAGE_SUMMARY = '部品を並べてつなぎ、学習するモデルを組み立てる。'

/**
 * 保存した後の, 次にすることの文
 *
 * ML-Studio に載せたとき nextStage があれば次の段階の名前で, null なら後ろに要る段階が無いと書く.
 * 単独では, 学習・評価の段階を名前で書く
 */
export function nextStepText(stage: Pick<StageValue, 'onStageChange' | 'nextStage'>): string {
  // ML-Studio が nextStage を渡していない (undefined) 状態は, 後ろに要る段階が無い (null) と分ける
  if (stage.onStageChange === undefined || stage.nextStage === undefined) {
    return `次にすること: ${STAGE_NAMES.train}の段階で、保存した定義を使って学習します。`
  }
  if (stage.nextStage === null) return '次にすること: この後に必要な段階はありません。'
  return `次にすること: ${STAGE_NAMES[stage.nextStage]}の段階へ進みます。`
}

/** ルートの部品が受け取った, ML-Studio とのやり取り (単独では選びを持たず, 通知はどこにも届かない) */
export interface StageValue {
  /** ML-Studio で選んだ問題の設定の識別子 (null は選んでいない) */
  project: string | null
  /** 部品の中で保存場所の別の問題の設定を選んだときに, その識別子で呼ぶ */
  onProjectChange: (project: string | null) => void
  /** ML-Studio に載せたか (アプリの名前とライトモードとダークモードの切り替えを出さない) */
  embedded: boolean
  /**
   * 段階をまたいで移ってほしいときに呼ぶ (単独では無い). path はその段階の中の行き先 (段階の URL の後ろに
   * 付ける部分). ML-Studio が受け取らなければ段階の頭を開く
   */
  onStageChange?: (stage: StageKey, path?: string) => void
  /** 次の段階の行き先 (null は後ろに要る段階が無い. 単独では無い) */
  nextStage?: StageKey | null
  /** 段階の物が変わったときに呼ぶ (単独では何もしない) */
  onProgressChange: () => void
  /** ML-Studio で選んだ段の名前 (段に分けた問題のときだけ. 単独と段に分けていない問題では null) */
  part: string | null
}

export const StageContext = createContext<StageValue>({
  project: null,
  onProjectChange: () => {},
  embedded: false,
  onProgressChange: () => {},
  part: null,
})

/** ルートの部品が受け取った, ML-Studio とのやり取りを使う */
export function useStage(): StageValue {
  return useContext(StageContext)
}

/**
 * problem.yaml の場所から, 問題の設定の識別子 (親のディレクトリの名前) を取る
 *
 * @param path - problem.yaml の場所 (区切りは `/` か `\`)
 */
export function problemIdOf(path: string): string | null {
  const parts = path.split(/[\\/]/).filter((part) => part !== '')
  return parts.length >= 2 ? (parts[parts.length - 2] ?? null) : null
}

/**
 * キーの押された所が部品の外 (ML-Studio の上部のバーなど) かを返す
 *
 * 部品の範囲はルートの部品が付ける `data-stage-root` の中. どこにも focus が無い (body) ときは
 * 部品の中として扱う
 *
 * @param target - キーの event の target
 */
export function outsideStage(target: EventTarget | null): boolean {
  if (!(target instanceof Element)) return false
  if (target === document.body || target === document.documentElement) return false
  return target.closest('[data-stage-root]') === null
}
