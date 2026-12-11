/** URL で開けるダイアログ (ML-Studio の進みの次の操作 `?dialog=project` が指す) */
export type UrlDialog = 'project'

/** 検索の引数の名前 */
const PARAM = 'dialog'

/** 今の URL の検索の引数が指すダイアログ (知らない値と無いときは null. URL は変えない) */
export function readUrlDialog(): UrlDialog | null {
  const value = new URLSearchParams(window.location.search).get(PARAM)
  return value === 'project' ? value : null
}

/**
 * 進捗の次の操作の行き先 (`next.path`. 例 `/?dialog=project`) が指すダイアログ
 * (行き先が無いか, 知らない値なら null)
 */
export function pathDialog(path: string | null | undefined): UrlDialog | null {
  if (!path) return null
  const query = path.includes('?') ? path.slice(path.indexOf('?') + 1).split('#')[0] : ''
  return new URLSearchParams(query).get(PARAM) === 'project' ? 'project' : null
}

/**
 * 今の URL からダイアログの引数を外す (再読み込みで開き直さないため. 知らない値は残す).
 * `dialog=…` の組だけを文字列から取り除き, 他の引数の書き方 (符号化, 順) は変えない.
 * パス, 位置の目印 (#) と履歴の状態は保ち, 履歴を増やさない
 */
export function clearUrlDialog(): void {
  if (readUrlDialog() === null) return
  const { pathname, search, hash } = window.location
  const rest = search
    .replace(/^\?/, '')
    .split('&')
    .filter((pair) => pair.split('=')[0] !== PARAM)
    .join('&')
  window.history.replaceState(
    window.history.state,
    '',
    `${pathname}${rest ? `?${rest}` : ''}${hash}`,
  )
}
