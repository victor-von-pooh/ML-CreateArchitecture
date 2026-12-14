import { useQueries } from '@tanstack/react-query'

import { useApi, type PretrainedInfo } from '../api/client'
import type { Spec, UnitSpec } from './graph'
import { licenseParams } from './license'

/** 学習済みの重みを読む部品のノード 1 つのライセンス (本体のノードは sub が null) */
export interface NodeLicense {
  node: string
  sub: string | null
  unit: string
  info: PretrainedInfo | null | undefined
}

/**
 * 定義の全てのノード (本体と部分モデルの中) のうち, 学習済みの重みを読む部品のライセンスを読む.
 * 詳細の欄と同じキーで読むので, 一度読んだものは読み直さない
 */
export function useLicenses(whole: Spec, units: Map<string, UnitSpec>): NodeLicense[] {
  const api = useApi()
  const targets = [
    ...Object.entries(whole.nodes).map(([node, def]) => ({ node, sub: null, def })),
    ...Object.entries(whole.subgraphs ?? {}).flatMap(([sub, graph]) =>
      Object.entries(graph.nodes ?? {}).map(([node, def]) => ({ node, sub, def })),
    ),
  ].flatMap(({ node, sub, def }) => {
    const weights = units.get(def.unit)?.weights_params ?? []
    if (weights.length === 0) return []
    return [{ node, sub, unit: def.unit, key: licenseParams(def.params ?? {}, weights) }]
  })
  const results = useQueries({
    queries: targets.map((target) => ({
      queryKey: ['pretrained', target.unit, target.key],
      queryFn: () =>
        api.pretrained(
          target.unit,
          Object.fromEntries(JSON.parse(target.key) as [string, unknown][]),
        ),
      staleTime: 10 * 60 * 1000,
      retry: false,
    })),
  })
  return targets.map((target, index) => ({
    node: target.node,
    sub: target.sub,
    unit: target.unit,
    info: results[index]?.data,
  }))
}
