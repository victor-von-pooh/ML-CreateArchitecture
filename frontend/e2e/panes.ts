// 画面の 3 つの欄 (① 決める欄, ② 調整する, ③ 詳しく見る) を扱う E2E テストの手伝い
import { expect, type Locator, type Page } from '@playwright/test'

/** ① 決める欄 (見出し「決めること」の欄) */
export function decide(page: Page): Locator {
  return page.getByRole('region', { name: '決めること' })
}

/**
 * たたんだ欄を開く (開いていれば何もしない). ボタンの名前は見出しと要約 (「既定のまま」など) が
 * つながるので, 頭だけで合わせる
 */
export async function openFold(page: Page, title: '調整する' | '詳しく見る'): Promise<void> {
  const button = page.getByRole('button', { name: new RegExp(`^${title}`) })
  if ((await button.getAttribute('aria-expanded')) !== 'true') await button.click()
  await expect(button).toHaveAttribute('aria-expanded', 'true')
}

/**
 * ② 調整する欄を開き, キャンバスが画面に収まるまで送る (キャンバスの一部が画面の外にあると,
 * 操作のたびに画面を送り, ノードを置く場所とドラッグの位置がずれるため)
 */
async function showEditor(page: Page): Promise<void> {
  await openFold(page, '調整する')
  const canvas = page.locator('.react-flow')
  await expect(canvas).toBeVisible()
  await canvas.evaluate((element) => element.scrollIntoView({ block: 'end' }))
}

/** 画面を開き, ② 調整する欄 (部品の一覧, キャンバス, 詳細と上の操作) を開く */
export async function openEditor(page: Page, path = '/'): Promise<void> {
  await page.goto(path)
  await showEditor(page)
}

/** 画面を読み込み直し, ② 調整する欄を開き直す (開いたかは画面の中だけで持つため) */
export async function reloadEditor(page: Page): Promise<void> {
  await page.reload()
  await showEditor(page)
}
