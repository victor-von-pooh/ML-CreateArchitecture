/// <reference lib="dom" />
// README の画面の例 (docs/images/*.png) と操作ガイドの図 (docs/images/guide/*.png) を撮るスクリプト (CI では動かさない).
// 先に別の端末で pnpm build と bash e2e/serve.sh を動かし, frontend で
// node e2e/screenshots.ts を実行する. 作業用の保存場所の場所は ~ で示す
import { mkdirSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { chromium, type Page } from '@playwright/test'

const port = Number(process.env.E2E_PORT ?? 8792)
const work = fileURLToPath(new URL('.work', import.meta.url))
const images = fileURLToPath(new URL('../../docs/images', import.meta.url))

/** 画面の文字と欄の値の作業用の保存場所の場所を ~ に置き換える */
function hidePrefix(prefix: string) {
  const swap = (text: string) => text.split(prefix).join('~')
  const hide = () => {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    for (let node = walker.nextNode(); node; node = walker.nextNode())
      if (node.nodeValue?.includes(prefix)) node.nodeValue = swap(node.nodeValue)
    for (const input of Array.from(document.querySelectorAll('input')))
      if (input.value.includes(prefix)) input.value = swap(input.value)
  }
  document.addEventListener('DOMContentLoaded', () => {
    new MutationObserver(hide).observe(document.body, {
      subtree: true,
      childList: true,
      characterData: true,
    })
  })
}

/** 操作ガイドの図 (docs/images/guide) の保存場所 */
const guide = fileURLToPath(new URL('../../docs/images/guide', import.meta.url))

/** 操作ガイドの 4 章で作る残差接続のモデル (my_residual) を保存場所に置く */
function writeResidual() {
  const models = `${work}/home/models`
  mkdirSync(models, { recursive: true })
  writeFileSync(
    `${models}/my_residual.yaml`,
    [
      'format_version: 1',
      'name: my_residual',
      'inputs:',
      '  x: {shape: [4, 16]}',
      'nodes:',
      '  linear1:',
      '    unit: nn.Linear',
      '    params: {in_features: 16, out_features: 16}',
      '    inputs: x',
      '  relu1:',
      '    unit: nn.ReLU',
      '    inputs: linear1',
      '  add1:',
      '    unit: op.Add',
      '    inputs: {xs: [relu1, x]}',
      '  linear2:',
      '    unit: nn.Linear',
      '    params: {in_features: 16, out_features: 3}',
      '    inputs: add1',
      'outputs:',
      '  out1: linear2',
      '',
    ].join('\n'),
  )
}

async function shoot(page: Page, name: string, dir = images) {
  await page.mouse.move(1590, 890)
  await page.waitForTimeout(800)
  await page.screenshot({ path: `${dir}/${name}.png` })
}

/** 下書きの残らない新しい画面を開く */
async function fresh() {
  const context = await browser.newContext({
    baseURL: `http://127.0.0.1:${port}`,
    viewport: { width: 1600, height: 900 },
    colorScheme: 'light',
    extraHTTPHeaders: { 'x-createarchitecture-token': 'e2e-token' },
  })
  await context.addInitScript(hidePrefix, work)
  const page = await context.newPage()
  page.on('dialog', (dialog) => void dialog.accept())
  await page.goto('/')
  return page
}

/** つながりの順に並べ, 全体を画面に収めてから拡大 (負なら縮小) する */
async function arrange(page: Page, zoom: number) {
  await page.getByRole('button', { name: '整列' }).click()
  await page.locator('.react-flow__controls-fitview').click()
  const button = zoom > 0 ? 'zoomin' : 'zoomout'
  for (let i = 0; i < Math.abs(zoom); i++)
    await page.locator(`.react-flow__controls-${button}`).click()
  await page.waitForTimeout(500)
}

async function openExample(page: Page, name: string, node: string, shape: string) {
  await page.getByRole('button', { name: '開く', exact: true }).click()
  await page.getByRole('button', { name, exact: true }).click()
  await page.locator(`[data-id="${node}"]`).getByText(shape).waitFor({ timeout: 20_000 })
}

/** 全結合 (16 → out) を置いて入力と出力につなぐ */
async function placeLinear(page: Page, out: string) {
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page
    .getByRole('button', { name: /^nn\.Linear/ })
    .first()
    .click()
  await page.getByLabel('in_features').fill('16')
  await page.getByLabel('in_features').press('Enter')
  await page.getByLabel('out_features').fill(out)
  await page.getByLabel('out_features').press('Enter')
  await page.getByLabel(/^input/).selectOption('x')
  await page.getByRole('button', { name: '出力' }).click()
  await page.getByLabel(/入力元/).selectOption('linear1')
}

const browser = await chromium.launch({ channel: 'chrome' })
let page = await fresh()

// VAE の雛形で, 再パラメータ化のノードを選ぶ
await openExample(page, 'vae', 'z', '[8, 8]')
await arrange(page, 2)
await page.locator('[data-id="z"]').getByText('z', { exact: true }).click()
await shoot(page, 'vae')

// CNN の例で, 畳み込みのノードを選ぶ
page = await fresh()
await openExample(page, 'cnn_classifier', 'head', '[4, 10]')
await arrange(page, 0)
await page.locator('[data-id="conv1"]').getByText('conv1', { exact: true }).click()
await shoot(page, 'cnn')

// 開くの一覧 (保存した定義, 同梱の例と雛形, 学習の実験の定義のコピー)
page = await fresh()
await page.getByRole('button', { name: '開く', exact: true }).click()
const open = page.getByRole('dialog', { name: '定義を開く' })
await open.getByRole('button', { name: 'vae', exact: true }).waitFor()
await shoot(page, 'open')

// 学習の実験の定義のコピーを探す
const copies = open.getByRole('region', { name: '学習の実験の定義のコピー' })
await copies.getByLabel('学習のプロジェクトか問題').fill(`${work}/project`)
await copies.getByRole('button', { name: '実験を探す' }).click()
const run = copies.getByRole('button', { name: /e2e_run/ })
await run.waitFor()
await run.scrollIntoViewIfNeeded()
await shoot(page, 'run_copy')

// 形のエラー (入る形 16 に対して in_features 8)
page = await fresh()
await placeLinear(page, '4')
await arrange(page, -3)
await page.locator('[data-id="linear1"]').click()
await page.getByLabel('in_features').fill('8')
await page.getByLabel('in_features').press('Enter')
await page.locator('header').getByText('エラー 1 件').waitFor({ timeout: 20_000 })
await page.locator('[data-id="linear1"]').click()
await shoot(page, 'error')

// データセットと学習のプロジェクト: 問題の設定を選び, 入力と出力を作る
page = await fresh()
await page.getByRole('button', { name: 'データセットと学習のプロジェクト' }).click()
const dialog = page.getByRole('dialog', { name: 'データセットと学習のプロジェクト' })
await dialog
  .getByRole('list', { name: '問題の設定の段階で保存した問題' })
  .getByRole('button', { name: /e2e の売上/ })
  .click()
const data = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
await data.getByRole('button', { name: '入力と出力を作る' }).click()
await data
  .getByRole('status')
  .getByText(/^データセットから入れました/)
  .waitFor()
await dialog.getByRole('group', { name: '保存先' }).waitFor()
await data.evaluate((el) => el.scrollIntoView({ block: 'start' }))
await shoot(page, 'dataset')

// パラメータの状態: 凍結と外部の重みを書き, 読んだ数を確かめる
page = await fresh()
await placeLinear(page, '4')
await arrange(page, -3)
await page.locator('header').getByText('エラー 0 件').waitFor({ timeout: 20_000 })
await page.locator('[data-id="linear1"]').click()
const state = page.getByRole('group', { name: 'パラメータの状態' })
await state.getByLabel('学習する').uncheck()
await state.getByLabel('外部の重み (weights)').selectOption('path')
await state.getByLabel(/ファイルのパス/).fill('e2e_base.pt')
await state.getByLabel(/ファイルのパス/).press('Enter')
await state.getByRole('button', { name: '付け替えを足す' }).click()
const rule = state.getByRole('group', { name: '付け替え 1' })
await rule.getByLabel(/^接頭辞/).fill('model.fc.')
await rule.getByLabel(/^接頭辞/).press('Enter')
await state.getByLabel(/合わない重みがあれば止める/).uncheck()
await state.getByRole('button', { name: '重みを読んで確認する' }).click()
const report = state.getByRole('status', { name: '重みの読み込みの報告' })
await report.getByText('linear1').waitFor({ timeout: 20_000 })
await report.scrollIntoViewIfNeeded()
await shoot(page, 'param_state')

// 操作ガイドの 4 章と 5 章: 残差接続のモデルと, 形のエラー
writeResidual()
page = await fresh()
await page.getByRole('button', { name: '開く', exact: true }).click()
await page.getByRole('button', { name: /^my_residual \d/ }).click()
await page.locator('[data-id="linear2"]').getByText('[4, 3]').waitFor({ timeout: 20_000 })
await arrange(page, 0)
await page.locator('[data-id="add1"]').getByText('add1', { exact: true }).click()
await shoot(page, 'residual', guide)
await page.locator('[data-id="linear2"]').getByText('linear2', { exact: true }).click()
await page.getByLabel('in_features').fill('15')
await page.getByLabel('in_features').press('Enter')
await page.locator('header').getByText('エラー 1 件').waitFor({ timeout: 20_000 })
await page.locator('[data-id="linear2"]').getByText('linear2', { exact: true }).click()
await shoot(page, 'error', guide)
await page.locator('.react-flow__pane').click({ position: { x: 200, y: 700 } })
await page.getByText('形の推定で失敗したもの').waitFor()
await shoot(page, 'overview', guide)

// 操作ガイドの 1 章から 8 章の図 (起動した直後, 最初のモデル, 開くの一覧, CNN と
// YAML と Python, 部分モデル, 別の定義を部品にする, 下書き)
page = await fresh()
await page.getByRole('button', { name: '開く', exact: true }).waitFor()
await shoot(page, 'home', guide)
await placeLinear(page, '4')
await page.getByLabel('保存する名前').fill('first_mlp')
await page.getByRole('button', { name: /^保存/ }).click()
await page.getByText('first_mlp に保存しました').waitFor()
await page
  .locator('.react-flow__node', { hasText: 'out1' })
  .getByText('out1', { exact: true })
  .click()
await shoot(page, 'first', guide)
await page.getByRole('button', { name: '開く', exact: true }).click()
await page.getByRole('button', { name: /^first_mlp \d/ }).waitFor()
await shoot(page, 'open', guide)
await page.keyboard.press('Escape')

page = await fresh()
await openExample(page, 'cnn_classifier', 'head', '[4, 10]')
await arrange(page, 2)
await shoot(page, 'cnn', guide)
await page.getByRole('button', { name: 'その他の操作' }).click()
await page.getByRole('menuitem', { name: 'YAML を見る' }).click()
await page.getByRole('dialog').waitFor()
await shoot(page, 'yaml', guide)
await page.keyboard.press('Escape')
await page.getByRole('button', { name: 'その他の操作' }).click()
await page.getByRole('menuitem', { name: 'Python のコードを見る' }).click()
await page.getByRole('dialog').waitFor()
await shoot(page, 'python', guide)
await page.keyboard.press('Escape')

page = await fresh()
await page.getByRole('button', { name: '開く', exact: true }).click()
await page.getByRole('button', { name: 'stacked_blocks', exact: true }).click()
await page.locator('[data-id="block1"]').waitFor({ timeout: 20_000 })
await arrange(page, 0)
await page.locator('[data-id="block1"]').getByText('block1', { exact: true }).click()
await page.locator('summary', { hasText: '部分モデルの中身' }).click()
await shoot(page, 'stacked', guide)
await page.locator('[data-id="block1"]').getByText('block1', { exact: true }).dblclick()
await page
  .getByText(/を編集中/)
  .first()
  .waitFor()
await shoot(page, 'stacked_inside', guide)
await page.keyboard.press('Escape')

page = await fresh()
await page.getByRole('button', { name: '別の定義を部品にする' }).click()
await page
  .getByRole('dialog')
  .getByRole('button', { name: /^first_mlp/ })
  .waitFor()
await shoot(page, 'subgraph_dialog', guide)
await page
  .getByRole('dialog')
  .getByRole('button', { name: /^first_mlp/ })
  .first()
  .click()
await page.locator('[data-id="x"]').click()
await page.getByPlaceholder('部品を探す').fill('sub.first_mlp')
await page
  .getByRole('button', { name: /^sub\.first_mlp/ })
  .first()
  .click()
await page.locator('header').getByRole('button', { name: '出力' }).click()
await page.locator('header').getByText('パラメータ数 68').waitFor({ timeout: 20_000 })
await arrange(page, 0)
await shoot(page, 'subgraph_use', guide)
await page.waitForTimeout(2500)
await page.reload()
await page.getByText(/の下書きがあります/).waitFor()
await shoot(page, 'draft', guide)

await browser.close()
