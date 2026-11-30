/** URL で開ける対話の枠 (殻の進みの次の操作 `?dialog=project` が指す) */
export type UrlDialog = 'project'

/** 検索の引数の名前 */
const PARAM = 'dialog'

/** 今の URL の検索の引数が指す対話の枠 (知らない値と無いときは null. URL は変えない) */
export function readUrlDialog(): UrlDialog | null {
  const value = new URLSearchParams(window.location.search).get(PARAM)
  return value === 'project' ? value : null
}

/**
 * 今の URL から対話の枠の引数を外す (再読み込みで開き直さないため. 知らない値は残す).
 * 経路, 他の引数 (殻の `project` など), 位置の印 (#) と履歴の状態は保ち, 履歴を増やさない
 */
export function clearUrlDialog(): void {
  if (readUrlDialog() === null) return
  const params = new URLSearchParams(window.location.search)
  params.delete(PARAM)
  const search = params.toString()
  const { pathname, hash } = window.location
  window.history.replaceState(
    window.history.state,
    '',
    `${pathname}${search ? `?${search}` : ''}${hash}`,
  )
}
