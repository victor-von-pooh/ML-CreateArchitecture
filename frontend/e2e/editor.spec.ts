import { readFileSync, rmSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { expect, test } from '@playwright/test'

import { decide, openEditor, openFold, reloadEditor } from './panes.ts'

// 保存と読み込みを含むので, 書いた順に実行
test.describe.configure({ mode: 'serial' })

// このファイルのテストが定義の保存場所 (e2e/serve.sh の作業用の保存場所) に
// 保存する定義
const saved = [
  'e2e_model',
  'keyboard_model',
  'e2e_broken',
  'e2e_src',
  'e2e_user',
  'e2e_download',
  'e2e_state',
  'e2e_unit',
  'e2e_reopen',
].map((name) => fileURLToPath(new URL(`.work/home/models/${name}.yaml`, import.meta.url)))

// 保存する前の形から始める (直列のテストの再試行は最初のテストからやり直す
// が, 前の試行が保存した定義は残り, 上書きの確認などの前提が崩れるため)
test.beforeAll(() => {
  for (const file of saved) rmSync(file, { force: true })
})

test('例を開くと, エラー無しで形とパラメータ数が出る', async ({ page }) => {
  await openEditor(page)
  // 画面の見出し (h1) は段階の名前の 1 つ (狭い画面では見えなくするので名前で合わせる)
  await expect(page.getByRole('heading', { level: 1 })).toHaveCount(1)
  await expect(page.getByRole('heading', { level: 1 })).toHaveText(/モデルの作成・選定/)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^cnn_classifier/ }).click()

  // 確認と形の推定の結果がノードと上の欄に出る
  // (エラー 0 件は確認の結果が届く前にも出るので, 例に固有の値を先に待つ)
  await expect(page.locator('[data-id="head"]')).toContainText('[4, 10]', { timeout: 20_000 })
  await expect(decide(page)).toContainText('パラメータ数 5.1K')
  await expect(decide(page)).toContainText('エラー 0 件')
})

test('例を開くと, 層の名前が読める倍率 (1.2) で入力の側から出る', async ({ page }) => {
  await openEditor(page)
  const scale = () =>
    page
      .locator('.react-flow__viewport')
      .evaluate((element) => /scale\(([\d.]+)\)/.exec(element.style.transform)?.[1])
  // 小さいモデル (全体が枠に入る) と大きいモデル (入らない) のどちらも 1.2
  for (const [example, input] of [
    ['mlp', 'x'],
    ['unet_segmentation', 'image'],
  ] as const) {
    await page.getByRole('button', { name: '開く' }).click()
    await page.getByRole('button', { name: example, exact: true }).click()
    await expect(page.getByRole('dialog')).toHaveCount(0)
    await expect.poll(scale).toBe('1.2')
    // 入力のノードは, キャンバスの枠の中に収まる
    await expect
      .poll(async () => {
        const canvas = (await page.locator('.react-flow').boundingBox())!
        const node = (await page.locator(`[data-id="${input}"]`).boundingBox())!
        return (
          node.x >= canvas.x &&
          node.y >= canvas.y &&
          node.x + node.width <= canvas.x + canvas.width &&
          node.y + node.height <= canvas.y + canvas.height
        )
      })
      .toBe(true)
  }
  // 大きいモデルは全体が入らないので, 枠の外に出るノードがある
  const outside = await page.evaluate(() => {
    const canvas = document.querySelector('.react-flow')!.getBoundingClientRect()
    return Array.from(document.querySelectorAll('.react-flow__node')).filter((node) => {
      const box = node.getBoundingClientRect()
      return box.right > canvas.right || box.bottom > canvas.bottom || box.top < canvas.top
    }).length
  })
  expect(outside).toBeGreaterThan(0)
})

test('② を開く前の Ctrl+S の案内は, キーボード (Enter) で ② を開くと消える', async ({ page }) => {
  await page.goto('/')
  const adjust = page.getByRole('button', { name: /^調整する/ })
  await adjust.focus()
  await page.keyboard.press('Control+s')
  const hint = page.getByText('保存するときは、「調整する」を開き、上の「保存」を押します。')
  await expect(hint).toBeVisible()
  await page.keyboard.press('Enter')
  await expect(adjust).toHaveAttribute('aria-expanded', 'true')
  await expect(hint).toHaveCount(0)
})

test('部品を置いて選択の欄でつなぎ, 保存して開き直す', async ({ page }) => {
  await openEditor(page)

  // 全結合の層を置いて引数を入れる
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page
    .getByRole('button', { name: /^nn\.Linear/ })
    .first()
    .click()
  await page.getByLabel('in_features').fill('16')
  await page.getByLabel('in_features').press('Enter')
  await page.getByLabel('out_features').fill('4')
  await page.getByLabel('out_features').press('Enter')

  // 入力ポートと出力を, 線を引かずに選択の欄でつなぐ
  await page.getByLabel(/^input/).selectOption('x')
  await page.getByRole('button', { name: '出力' }).click()
  await page.getByLabel(/入力元/).selectOption('linear1')
  await expect(page.locator('.react-flow__edge')).toHaveCount(2)
  await expect(decide(page)).toContainText('パラメータ数 68', { timeout: 20_000 })
  await expect(decide(page)).toContainText('エラー 0 件')

  // 名前を付けて保存すると, 保存していない変更の目印が消える
  // (再実行で同じ名前の定義が既にある場合は, 上書きの確認に答える)
  page.on('dialog', (dialog) => void dialog.accept())
  await page.getByLabel('保存する名前').fill('e2e_model')
  await page.getByRole('button', { name: /^保存/ }).click()
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()

  // 新しく作ってから開き直すと, 同じ定義
  await page.getByRole('button', { name: '新規' }).click()
  await expect(page.locator('[data-id="linear1"]')).toHaveCount(0)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^e2e_model \d/ }).click()
  await expect(page.locator('[data-id="linear1"]')).toBeVisible()
  await expect(page.locator('.react-flow__edge')).toHaveCount(2)
})

test('線を選んで Delete で外すと, エラーが出る', async ({ page }) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^e2e_model \d/ }).click()
  await expect(page.locator('.react-flow__edge')).toHaveCount(2)

  // 入力から全結合への線を外すと, 必須のポートが未接続のエラー
  // 開いた直後は表示の範囲を合わせる動きで線が動くので, 選べるまで押し直す
  const edge = page.locator('.react-flow__edge').first()
  await expect(async () => {
    await edge.locator('path').first().click({ force: true })
    await expect(edge).toHaveClass(/selected/, { timeout: 1000 })
  }).toPass({ timeout: 10_000 })

  // 部品の範囲の外 (ML-Studio の上部のバーのボタンの代わり) に focus があるときの Delete では消さない
  await page.evaluate(() => {
    const button = document.createElement('button')
    button.textContent = 'ML-Studio のボタン'
    document.body.prepend(button)
  })
  await page.getByRole('button', { name: 'ML-Studio のボタン' }).focus()
  await page.keyboard.press('Delete')
  await page.keyboard.press('Backspace')
  await expect(page.locator('.react-flow__edge')).toHaveCount(2)
  await expect(edge).toHaveClass(/selected/)

  // focus を外す (どこにも focus が無い) と, Delete で消える
  await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur())
  await page.keyboard.press('Delete')
  await expect(page.locator('.react-flow__edge')).toHaveCount(1)
  await expect(decide(page)).toContainText('エラー 1 件', { timeout: 20_000 })
})

test('合わない値はその場で理由を出し, ダイアログを閉じると元の所に戻る', async ({ page }) => {
  await openEditor(page)

  // 整数の引数に文字, 範囲の外の数を入れると理由が出て, 直すと消える
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page
    .getByRole('button', { name: /^nn\.Linear/ })
    .first()
    .click()
  const field = page.getByLabel('in_features')
  await field.fill('abc')
  await field.press('Enter')
  await expect(page.getByText('整数を入れてください。', { exact: true })).toBeVisible()
  await expect(field).toHaveAttribute('aria-invalid', 'true')
  // 欄の下のエラーは欄の説明として読み, 打つたびに読み上げない (alert にしない)
  await expect(field).toHaveAccessibleDescription(/整数を入れてください/)
  await expect(page.getByRole('alert')).toHaveCount(0)
  // 正しい値でエラーを消してから, 範囲の外の 0 を入れる
  // (エラーメッセージは ML-ModelControl が決めるので写さず, 欄の状態と説明が変わったことで確認する)
  await field.fill('8')
  await field.press('Enter')
  await expect(field).toHaveAttribute('aria-invalid', 'false')
  await field.fill('0')
  await field.press('Enter')
  await expect(field).toHaveAttribute('aria-invalid', 'true')
  await expect(field).not.toHaveAccessibleDescription(/整数を入れてください/)
  await field.fill('8')
  await field.press('Enter')
  await expect(field).toHaveAttribute('aria-invalid', 'false')

  // ダイアログを閉じるボタンで閉じても, 定義を開いて上の操作が作り直されても,
  // 開いたボタンに戻る
  const open = page.getByRole('button', { name: '開く' })
  await open.click()
  await page.getByRole('dialog').getByRole('button', { name: '閉じる' }).click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await expect(open).toBeFocused()
  await openFold(page, '詳しく見る')
  await page.getByRole('button', { name: 'YAML を見る' }).click()
  await page.getByRole('dialog').getByRole('button', { name: '閉じる' }).click()
  await expect(page.getByRole('button', { name: 'YAML を見る' })).toBeFocused()
  page.once('dialog', (dialog) => void dialog.accept())
  await open.click()
  await page.getByRole('button', { name: /^e2e_model \d/ }).click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await expect(page.getByRole('button', { name: '開く' })).toBeFocused()
})

test('元に戻す・やり直すで, 部品の追加と引数の変更を戻せる', async ({ page }) => {
  await openEditor(page)
  const undo = page.getByRole('button', { name: '元に戻す' })
  const redo = page.getByRole('button', { name: 'やり直す' })
  await expect(undo).toBeDisabled()

  // 部品を置いて引数を変え, 引数の変更から順に戻す
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page
    .getByRole('button', { name: /^nn\.Linear/ })
    .first()
    .click()
  await expect(page.locator('[data-id="linear1"]')).toBeVisible()
  await page.waitForTimeout(600)
  await page.getByLabel('in_features').fill('8')
  await page.getByLabel('in_features').press('Enter')
  await page.locator('.react-flow__pane').click({ position: { x: 5, y: 5 } })
  await page.waitForTimeout(600)
  await page.keyboard.press('ControlOrMeta+z')
  await page.locator('[data-id="linear1"]').click()
  await expect(page.getByLabel('in_features')).toHaveValue('')
  await page.locator('.react-flow__pane').click({ position: { x: 5, y: 5 } })
  await undo.click()
  await expect(page.locator('[data-id="linear1"]')).toHaveCount(0)

  // やり直すと部品が戻る
  await redo.click()
  await expect(page.locator('[data-id="linear1"]')).toBeVisible()

  // 欄を通るだけ (値を変えない) では履歴に残らず, やり直しが消えない
  await page.locator('[data-id="linear1"]').click()
  await page.getByLabel('in_features').focus()
  await page.getByLabel('in_features').blur()
  await expect(redo).toBeEnabled()
  await page.locator('.react-flow__pane').click({ position: { x: 5, y: 5 } })
  await page.keyboard.press('ControlOrMeta+Shift+z')
  await page.locator('[data-id="linear1"]').click()
  await expect(page.getByLabel('in_features')).toHaveValue('8')
  // 打ちかけの文字が無い欄の中の Ctrl+Z は定義を戻し, 欄にも出す
  await page.getByLabel('in_features').press('ControlOrMeta+z')
  await expect(page.getByLabel('in_features')).toHaveValue('')
  await expect(page.locator('[data-id="linear1"]')).toBeVisible()
  await expect(redo).toBeEnabled()
  // 打ちかけの文字がある間の Ctrl+Z は, ブラウザの文字の取り消し (定義は戻さない)
  await page.getByLabel('in_features').pressSequentially('3')
  await page.getByLabel('in_features').press('ControlOrMeta+z')
  await expect(page.locator('[data-id="linear1"]')).toBeVisible()
})

test('整列で, つながりの順に左から右へ並べ直し, 元に戻せる', async ({ page }) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^residual_mlp/ }).click()
  const box = async (id: string) => (await page.locator(`[data-id="${id}"]`).boundingBox())!
  // 左にあるか (この例は折り返さない長さ. 飛び越すつなぎのために上下には
  // ずれる)
  const before = async (a: string, b: string) => (await box(a)).x < (await box(b)).x

  // 並べ直すと, 入力, その先のノードの順に右へ
  await page.getByRole('button', { name: '整列' }).click()
  await page.waitForTimeout(400)
  expect(await before('x', 'fc1')).toBe(true)
  expect(await before('fc1', 'act')).toBe(true)
  expect(await before('act', 'add')).toBe(true)
  expect(await before('add', 'head')).toBe(true)
  await page.screenshot({ path: 'test-results/arranged.png' })

  // 元に戻すで, 並べ直す前の位置
  await page.getByRole('button', { name: '元に戻す' }).click()
  await expect(page.getByRole('button', { name: '元に戻す' })).toBeDisabled()
})

test('ノードを引数ごと複製し, 写して貼れる', async ({ page }) => {
  await openEditor(page)
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page
    .getByRole('button', { name: /^nn\.Linear/ })
    .first()
    .click()
  await page.getByLabel('in_features').fill('16')
  await page.getByLabel('in_features').press('Enter')

  // 複製のボタンで, 引数の同じコピーが選ばれる
  await page.getByRole('button', { name: '複製' }).click()
  await expect(page.locator('[data-id="linear2"]')).toBeVisible()
  await expect(page.getByLabel('名前', { exact: true })).toHaveValue('linear2')
  await expect(page.getByLabel('in_features')).toHaveValue('16')

  // Ctrl+C でコピーし, 何も選ばずに Ctrl+V で貼る. Ctrl+D でも複製
  await page.locator('[data-id="linear1"]').click()
  await page.keyboard.press('ControlOrMeta+c')
  await page.locator('.react-flow__pane').click({ position: { x: 5, y: 5 } })
  await page.keyboard.press('ControlOrMeta+v')
  await expect(page.locator('[data-id="linear3"]')).toBeVisible()
  await page.keyboard.press('ControlOrMeta+d')
  await expect(page.locator('[data-id="linear4"]')).toBeVisible()
  await expect(page.getByLabel('in_features')).toHaveValue('16')
})

test('出力を選んだ後も欄が残らず, 形の推定の失敗をエラーに数え, 上書きは確かめる', async ({
  page,
  request,
}) => {
  await openEditor(page)

  // 出力を選んでから入力を選ぶと, 名前の欄は 1 つ
  await page.getByRole('button', { name: '出力', exact: true }).click()
  await page.getByRole('button', { name: '入力', exact: true }).click()
  await expect(page.getByLabel('名前', { exact: true })).toHaveCount(1)
  await expect(page.getByLabel('名前', { exact: true })).toHaveValue('input1')

  // 形の合わない全結合の層は, 形の推定の失敗としてエラーに数える
  await page.getByRole('button', { name: '開く' }).click()
  page.once('dialog', (dialog) => void dialog.accept())
  await page.getByRole('button', { name: /^cnn_classifier/ }).click()
  // cnn_classifier は読める倍率では全体が入らず, head は枠の外にあるので, 全体に合わせてから押す
  await expect(page.locator('[data-id="head"]')).toBeVisible()
  await page.getByRole('button', { name: '全体に合わせる' }).click()
  await page.locator('[data-id="head"]').click()
  await page.getByLabel('in_features').fill('99')
  await page.getByLabel('in_features').press('Enter')
  await expect(decide(page)).toContainText('エラー 1 件', { timeout: 20_000 })
  await page.locator('.react-flow__pane').click({ position: { x: 5, y: 5 } })
  await expect(page.getByRole('region', { name: '形の推定で失敗したもの' })).toContainText('head')

  // 保存した定義 (前のテストで保存した e2e_model) と同じ名前で保存する
  // 場合は確かめ, 断れば保存しない
  const before = await (await request.get('/api/models/e2e_model')).text()
  await page.getByLabel('保存する名前').fill('e2e_model')
  let asked = ''
  page.once('dialog', (dialog) => {
    asked = dialog.message()
    void dialog.dismiss()
  })
  await page.getByRole('button', { name: /^保存/ }).click()
  await expect.poll(() => asked).toContain('e2e_model')
  await page.waitForTimeout(500)
  expect(await (await request.get('/api/models/e2e_model')).text()).toBe(before)
  await expect(page.getByRole('button', { name: '保存 *' })).toBeVisible()
})

test('狭い画面では上の操作をアイコンにし, ミニマップを出さない', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 })
  await openEditor(page)
  // 文字は読み上げの名前として残り, ② の上の操作は 1 行
  for (const name of ['整列', '入力', '出力']) {
    await expect(page.getByRole('button', { name, exact: true })).toBeVisible()
  }
  // データセットと学習のプロジェクトは, 狭い画面でも文字で出す
  await expect(
    page.getByRole('button', { name: 'データセットと学習のプロジェクト', exact: true }),
  ).toContainText('データセットと学習のプロジェクト')
  // ② の上の操作のバーは 1 行で約 44px (下の余白を含む). 2 行に折り返すと 80px を超えるので,
  // 間の 64 を上限にする
  const bar = page.getByRole('button', { name: '新規', exact: true }).locator('..')
  expect((await bar.boundingBox())!.height).toBeLessThan(64)
  // 新規の直後 (部品が無い) は, エラーの数ではなく始め方
  await expect(decide(page)).toContainText('部品なし')
  await expect(page.locator('.react-flow__minimap')).toBeHidden()
})

test('保存した定義を開くの一覧から消せる', async ({ page }) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  const dialog = page.getByRole('dialog')
  await expect(dialog.getByRole('button', { name: /^e2e_model \d/ })).toBeVisible()

  // 確認を断ると残り, 受け入れると一覧から外れる
  page.once('dialog', (confirm) => void confirm.dismiss())
  await dialog.getByRole('button', { name: 'e2e_model を消す' }).click()
  await expect(dialog.getByRole('button', { name: /^e2e_model \d/ })).toBeVisible()
  page.once('dialog', (confirm) => void confirm.accept())
  await dialog.getByRole('button', { name: 'e2e_model を消す' }).click()
  await expect(dialog.getByRole('button', { name: /^e2e_model \d/ })).toHaveCount(0)
})

test('組み立ての途中 (出力が無い, つないでいないノードがある) でも形を出す', async ({ page }) => {
  await openEditor(page)

  // 出力を置く前でも, つないだノードには形が出る
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page
    .getByRole('button', { name: /^nn\.Linear/ })
    .first()
    .click()
  await page.getByLabel('in_features').fill('16')
  await page.getByLabel('in_features').press('Enter')
  await page.getByLabel('out_features').fill('4')
  await page.getByLabel('out_features').press('Enter')
  await page.getByLabel(/^input/).selectOption('x')
  await expect(page.locator('[data-id="linear1"]')).toContainText('[4, 4]', { timeout: 20_000 })

  // 複製したつないでいないノードがあっても, 他のノードの形は消えない
  await page.getByRole('button', { name: '複製' }).click()
  await expect(page.locator('[data-id="linear2"]')).toBeVisible()
  await page.waitForTimeout(1500)
  await expect(page.locator('[data-id="linear1"]')).toContainText('[4, 4]')
  await expect(decide(page)).toContainText('パラメータ数 68')
})

test('複数つなぐポートの入力元を並べ替えられる', async ({ page }) => {
  await openEditor(page)
  await page.getByPlaceholder('部品を探す').fill('op.Concat')
  await page
    .getByRole('button', { name: /^op\.Concat/ })
    .first()
    .click()
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page
    .getByRole('button', { name: /^nn\.ReLU / })
    .first()
    .click()
  await page.getByLabel(/^input/).selectOption('x')

  // concat1 に x と relu1 の順でつなぎ, relu1 を上へ
  await page.locator('[data-id="concat1"]').click()
  await page.getByLabel('xs に入力元を足す').selectOption('x')
  await page.getByLabel('xs に入力元を足す').selectOption('relu1')
  await page.getByRole('button', { name: 'xs の 2 番目の入力元 relu1 を上へ' }).click()
  // 動かした先の行のボタンにフォーカスが移る (先頭なので下へ)
  await expect(
    page.getByRole('button', { name: 'xs の 1 番目の入力元 relu1 を下へ' }),
  ).toBeFocused()
  await expect(
    page.getByRole('button', { name: 'xs の 1 番目の入力元 relu1 を外す' }),
  ).toBeVisible()
  await expect(page.getByRole('button', { name: 'xs の 2 番目の入力元 x を外す' })).toBeVisible()
})

test('大きすぎて形を推定しない場合は, 上の欄で知らせる', async ({ page }) => {
  await openEditor(page)
  await page.locator('[data-id="x"]').click()
  await page.getByLabel('shape').fill('[100000, 100000]')
  await page.getByLabel('shape').press('Enter')
  await expect(decide(page)).toContainText('形は未推定', { timeout: 20_000 })
  await page.getByLabel('shape').fill('[4, 16]')
  await page.getByLabel('shape').press('Enter')
  await expect(decide(page)).not.toContainText('形は未推定', { timeout: 20_000 })
})

test('キーボードだけで部品を置き, 名前を変えて戻し, Ctrl+S で保存する', async ({ page }) => {
  await openEditor(page)

  // 検索欄の Enter で部品を置き, 引数の最初の欄に移る (名前の欄ではなく)
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await expect(page.locator('[data-id="linear1"]')).toBeVisible()
  await expect(page.getByLabel('in_features')).toBeFocused()

  // 名前を Enter で変えても名前の欄に残り, 元に戻すと元の名前を選んだまま
  await page.getByLabel('名前', { exact: true }).fill('fc')
  await page.getByLabel('名前', { exact: true }).press('Enter')
  await expect(page.getByLabel('名前', { exact: true })).toBeFocused()
  await expect(page.getByLabel('名前', { exact: true })).toHaveValue('fc')
  await page.locator('.react-flow__pane').click({ position: { x: 5, y: 5 } })
  await page.locator('[data-id="fc"]').click()
  await page.keyboard.press('ControlOrMeta+z')
  await expect(page.getByLabel('名前', { exact: true })).toHaveValue('linear1')

  // 保存する名前の欄の中でも Ctrl+S で保存する (保存していない変更の目印が消える)
  await page.getByLabel('保存する名前').fill('keyboard_model')
  await page.getByLabel('保存する名前').press('ControlOrMeta+s')
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()
})

test('保存した定義を部分モデルとして写し, 部品として置いてつなぐ', async ({ page }) => {
  await openEditor(page)

  // 同梱の例を部分モデルとして写すと, 部品の一覧の「部分モデル」に出る
  await page.getByRole('button', { name: '別の定義を部品にする' }).click()
  await page.getByRole('button', { name: /^residual_mlp/ }).click()
  const unit = page.getByRole('button', { name: /^sub\.residual_mlp/ })
  await expect(unit).toBeVisible()

  // 置いて入力と出力をつなぐと, 部分モデルの出力の形とパラメータ数が出る
  await unit.click()
  await page.getByLabel(/^x/).selectOption('x')
  await page.getByRole('button', { name: '出力', exact: true }).click()
  await page.getByLabel(/入力元/).selectOption('residual_mlp1')
  await expect(page.locator('[data-id="residual_mlp1"]')).toContainText('[4, 3]', {
    timeout: 20_000,
  })
  await expect(decide(page)).toContainText('エラー 0 件')

  // 使っている部分モデルは消せず, ノードを消すと消せる
  await page.getByRole('button', { name: '部分モデル sub.residual_mlp を消す' }).click()
  await expect(page.getByRole('status').filter({ hasText: '消せません' })).toBeVisible()
  await expect(unit).toBeVisible()

  // 中身は詳細で読める
  await page.locator('[data-id="residual_mlp1"]').click()
  await page.getByText('部分モデルの中身', { exact: true }).click()
  await expect(page.locator('aside[aria-label="詳細"]')).toContainText('fc1: nn.Linear')
  await page.locator('[data-id="residual_mlp1"]').click()
  await page.keyboard.press('Delete')
  await page.getByRole('button', { name: '部分モデル sub.residual_mlp を消す' }).click()
  await expect(unit).toHaveCount(0)
  await expect(page.getByRole('status').filter({ hasText: '消しました' })).toBeVisible()
})

test('エラーのある定義を部分モデルにする前に確かめる', async ({ page }) => {
  // 必須の引数と入力元の無い層だけの定義を保存
  await openEditor(page)
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page
    .getByRole('button', { name: /^nn\.Linear/ })
    .first()
    .click()
  await page.getByLabel('保存する名前').fill('e2e_broken')
  await page.getByRole('button', { name: /^保存 \*/ }).click()
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()
  await page.getByRole('button', { name: '新規' }).click()

  // 写すかを確かめ, 断るとコピーしない
  let asked = ''
  page.once('dialog', (dialog) => {
    asked = dialog.message()
    void dialog.dismiss()
  })
  await page.getByRole('button', { name: '別の定義を部品にする' }).click()
  await page.getByRole('button', { name: /^e2e_broken/ }).click()
  await expect.poll(() => asked).toContain('エラーが')
  await page.getByRole('button', { name: '閉じる' }).click()
  await expect(page.getByRole('button', { name: /^sub\.e2e_broken/ })).toHaveCount(0)
})

// 画面で使わない言い方の例 (ML-ModelControl が返す文にも当てはめる)
const AVOIDED = ['誤り', '削除', '追加', 'キャンセル']

test('ML-ModelControl が返すエラーと通知の文に, 画面で使わない言い方が出ない', async ({ page }) => {
  // エラーのある定義 (必須の引数と入力元の無い層) を開き, 確認のエラーを詳細に出す
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^e2e_broken \d/ }).click()
  await expect(decide(page)).toContainText(/エラー [1-9]\d* 件/, { timeout: 20_000 })
  await page.locator('[data-id="linear1"]').click()
  for (const word of AVOIDED) await expect(page.locator('body')).not.toContainText(word)

  // 学習済みの重みのライセンスの通知 (ML-ModelControl の文)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^bert_classifier/ }).click()
  await page.locator('[data-id="bert"]').click()
  const license = page.getByRole('region', { name: '学習済みの重みのライセンス' })
  await expect(license).toContainText('警告', { timeout: 20_000 })
  for (const word of AVOIDED) await expect(page.locator('body')).not.toContainText(word)
})

test('部分モデルの中身を編集し, 本体に戻ると使うノードの形が変わる', async ({ page }) => {
  await openEditor(page)
  await page.getByRole('button', { name: '別の定義を部品にする' }).click()
  await page.getByRole('button', { name: /^residual_mlp/ }).click()
  await page.getByRole('button', { name: /^sub\.residual_mlp/ }).click()
  await page.getByLabel(/^x/).selectOption('x')
  await page.getByRole('button', { name: '出力', exact: true }).click()
  await page.getByLabel(/入力元/).selectOption('residual_mlp1')
  await expect(page.locator('[data-id="residual_mlp1"]')).toContainText('[4, 3]', {
    timeout: 20_000,
  })

  // 中身を編集して, 最後の層の出力を 5 にする
  await page.locator('[data-id="residual_mlp1"]').click()
  await page.getByRole('button', { name: '部分モデルの中身を編集' }).click()
  await expect(page.getByRole('complementary', { name: '編集している部分モデル' })).toContainText(
    'sub.residual_mlp',
  )
  // 編集している部分モデル自身は部品の一覧に出ない (循環)
  await expect(page.getByRole('button', { name: /^sub\.residual_mlp/ })).toHaveCount(0)
  await page.locator('[data-id="head"]').click()
  await page.getByLabel('out_features').fill('5')
  await page.getByLabel('out_features').press('Enter')
  // 中の形は, 本体で使う所に入る形 (例の [8, 16] ではなく本体の [4, 16]) で推定
  await expect(page.locator('[data-id="head"]')).toContainText('[4, 5]', { timeout: 20_000 })
  // YAML は書いたままの入力の形 (推定に使った本体の形ではない)
  await openFold(page, '詳しく見る')
  await page.getByRole('button', { name: 'YAML を見る' }).click()
  await expect(page.getByRole('dialog')).toContainText('shape: [8, 16]')
  await page.getByRole('button', { name: '閉じる' }).click()
  await expect(page.getByRole('complementary', { name: '編集している部分モデル' })).toContainText(
    'ノード residual_mlp1 に入る形',
  )

  // 本体に戻ると, 部分モデルを使うノードの形が変わり, 元に戻すで戻る
  await page.getByRole('button', { name: '本体', exact: true }).click()
  await expect(page.locator('[data-id="residual_mlp1"]')).toContainText('[4, 5]', {
    timeout: 20_000,
  })
  await page.keyboard.press('ControlOrMeta+z')
  await expect(page.locator('[data-id="residual_mlp1"]')).toContainText('[4, 3]', {
    timeout: 20_000,
  })
})

test('元の定義を直した後に, 部分モデルを写し直せる', async ({ page }) => {
  page.on('dialog', (dialog) => void dialog.accept())
  // 写す元の定義 (x → 全結合 16 → 4)
  await openEditor(page)
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page
    .getByRole('button', { name: /^nn\.Linear/ })
    .first()
    .click()
  await page.getByLabel('in_features').fill('16')
  await page.getByLabel('in_features').press('Enter')
  await page.getByLabel('out_features').fill('4')
  await page.getByLabel('out_features').press('Enter')
  await page.getByLabel(/^input/).selectOption('x')
  await page.getByRole('button', { name: '出力', exact: true }).click()
  await page.getByLabel(/入力元/).selectOption('linear1')
  await page.getByLabel('保存する名前').fill('e2e_src')
  await page.getByRole('button', { name: /^保存 \*/ }).click()
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()

  // 写して使う定義
  await page.getByRole('button', { name: '新規' }).click()
  await page.getByRole('button', { name: '別の定義を部品にする' }).click()
  await page.getByRole('button', { name: /^e2e_src/ }).click()
  await page.getByRole('button', { name: /^sub\.e2e_src/ }).click()
  await page.getByLabel(/^x/).selectOption('x')
  await page.getByRole('button', { name: '出力', exact: true }).click()
  await page.getByLabel(/入力元/).selectOption('e2e_src1')
  await expect(page.locator('[data-id="e2e_src1"]')).toContainText('[4, 4]', { timeout: 20_000 })
  await page.getByLabel('保存する名前').fill('e2e_user')
  await page.getByRole('button', { name: /^保存 \*/ }).click()
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()

  // 元の定義の出力を 8 にして保存
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^e2e_src \d/ }).click()
  // 開いた直後は読める倍率へ動く途中で, 押した所がノードから外れることがある
  await expect(async () => {
    await page.locator('[data-id="linear1"]').click()
    await expect(page.getByLabel('名前', { exact: true })).toHaveValue('linear1', {
      timeout: 2_000,
    })
    await expect(page.getByLabel('out_features')).toBeVisible({ timeout: 2_000 })
  }).toPass()
  await page.getByLabel('out_features').fill('8')
  await page.getByLabel('out_features').press('Enter')
  await page.getByRole('button', { name: /^保存 \*/ }).click()
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()

  // 使う定義を開いてコピーし直すと, 形が変わる
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^e2e_user \d/ }).click()
  await expect(page.locator('[data-id="e2e_src1"]')).toContainText('[4, 4]', { timeout: 20_000 })
  await page
    .getByRole('button', { name: '部分モデル sub.e2e_src を元の定義からコピーし直す' })
    .click()
  await expect(page.locator('[data-id="e2e_src1"]')).toContainText('[4, 8]', { timeout: 20_000 })
})

test('選んでいるものから新しい部品へ線を引き, 出力はつながっていないノードにつなぐ', async ({
  page,
}) => {
  await openEditor(page)
  await page.locator('[data-id="x"]').click()
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await expect(page.locator('.react-flow__edge')).toHaveCount(1)
  await page.getByRole('button', { name: '出力', exact: true }).click()
  await expect(page.locator('.react-flow__edge')).toHaveCount(2)
  await expect(decide(page)).toContainText('エラー 0 件', { timeout: 20_000 })

  // 詳細に入る形と出る形が出る
  await page.locator('[data-id="relu1"]').click()
  await expect(page.locator('aside[aria-label="詳細"]')).toContainText('input ← x: [4, 16]')
})

test('ポートの多いノードも幅を超えず, 例を開いたときにノードが重ならない', async ({ page }) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^transformer_encoder/ }).click()
  await expect(page.locator('[data-id="layer1"]')).toContainText('[', { timeout: 20_000 })
  const boxes = await page.locator('.react-flow__node').evaluateAll((nodes) =>
    nodes.map((node) => {
      const rect = node.getBoundingClientRect()
      return { x: rect.x, y: rect.y, right: rect.right, bottom: rect.bottom }
    }),
  )
  for (const [index, a] of boxes.entries()) {
    for (const b of boxes.slice(index + 1)) {
      const overlap = a.x < b.right && b.x < a.right && a.y < b.bottom && b.y < a.bottom
      expect(overlap).toBe(false)
    }
  }
})

test('部分モデルを 1 つのノードだけのものにし, Esc で本体に戻り, / で部品を探す', async ({
  page,
}) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^stacked_blocks/ }).click()
  await expect(page.locator('[data-id="block2"]')).toContainText('[8, 64]', { timeout: 20_000 })
  // stacked_blocks は読める倍率では全体が入らず, block2 は枠の右端にかかるので, 全体に合わせてから押す
  await page.getByRole('button', { name: '全体に合わせる' }).click()

  // block2 だけの部分モデルにして中身を変えても, 他のブロックは変わらない
  await page.locator('[data-id="block2"]').click()
  await page.getByRole('button', { name: 'このノードだけの部分モデルにする' }).click()
  await expect(page.locator('[data-id="block2"]')).toContainText('sub.res_block_block2')
  await page.getByRole('button', { name: '部分モデルの中身を編集' }).click()
  // Esc で本体に戻る (選んでいるものの選択も外れる)
  await page.locator('[data-id="act"]').click()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('complementary', { name: '編集している部分モデル' })).toHaveCount(0)
  // 本体に戻ると読める倍率に戻るので, もう一度全体に合わせる
  await page.getByRole('button', { name: '全体に合わせる' }).click()
  // 1 つのノードだけが使う部分モデルには, 写す操作を出さない
  await page.locator('[data-id="block2"]').click()
  await expect(page.getByRole('button', { name: 'このノードだけの部分モデルにする' })).toHaveCount(
    0,
  )
  await expect(page.locator('[data-id="block1"]')).toContainText('sub.res_block')

  // / で部品を探す欄に移る
  await page.locator('.react-flow__pane').click({ position: { x: 5, y: 5 } })
  await page.keyboard.press('/')
  await expect(page.getByPlaceholder('部品を探す')).toBeFocused()
})

test('保存すると通知が出て, YAML と Python のコードをファイルとして保存できる', async ({
  page,
}) => {
  page.on('dialog', (dialog) => void dialog.accept())
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^mlp/ }).click()
  // 開いた定義の名前で上の操作を作り直してから名前を変える
  await expect(page.getByLabel('保存する名前')).toHaveValue('mlp')
  await page.getByLabel('保存する名前').fill('e2e_download')
  await page.getByRole('button', { name: /^保存/ }).click()
  await expect(
    page.getByRole('status').filter({ hasText: 'e2e_download に保存しました' }),
  ).toBeVisible()

  await openFold(page, '詳しく見る')
  await page.getByRole('button', { name: 'Python のコードを見る' }).click()
  const python = page.waitForEvent('download')
  await page.getByRole('button', { name: 'e2e_download.py をダウンロード' }).click()
  expect((await python).suggestedFilename()).toBe('e2e_download.py')
  await page.getByRole('button', { name: '閉じる' }).click()

  await openFold(page, '詳しく見る')
  await page.getByRole('button', { name: 'YAML を見る' }).click()
  const yaml = page.waitForEvent('download')
  await page.getByRole('button', { name: 'e2e_download.yaml をダウンロード' }).click()
  expect((await yaml).suggestedFilename()).toBe('e2e_download.yaml')
})

test('部品の一覧からキャンバスにドラッグして置ける', async ({ page }) => {
  await openEditor(page)
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  const source = page.getByRole('button', { name: /^nn\.ReLU/ }).first()
  await source.dragTo(page.locator('.react-flow__pane'), { targetPosition: { x: 500, y: 400 } })
  await expect(page.locator('[data-id="relu1"]')).toBeVisible()
  // ドラッグで置いた場合は線を引かない
  await expect(page.locator('.react-flow__edge')).toHaveCount(0)
})

test('狭い画面では左右の欄を畳んで始まり, 開いて使える', async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 })
  await openEditor(page)
  await expect(page.locator('[data-id="x"]')).toBeVisible()
  await expect(page.getByRole('complementary', { name: '部品の一覧' })).toBeHidden()
  await expect(page.getByRole('complementary', { name: '詳細' })).toBeHidden()

  // / で部品の一覧を開いて検索に移り, Enter で置くと詳細も開く
  await page.keyboard.press('/')
  await expect(page.getByPlaceholder('部品を探す')).toBeFocused()
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await expect(page.getByRole('complementary', { name: '詳細' })).toBeVisible()

  // 畳むボタンで閉じる
  await page.getByRole('button', { name: '部品の一覧を畳む' }).click()
  await expect(page.getByRole('complementary', { name: '部品の一覧' })).toBeHidden()
})

test('幅 390 では左右の欄を図の上に 1 つずつ重ね, 図が潰れずページも横に広がらない', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await openEditor(page)
  const palette = page.getByRole('complementary', { name: '部品の一覧' })
  const detail = page.getByRole('complementary', { name: '詳細' })
  const canvas = page.locator('main#canvas')
  const pageWidth = () => page.evaluate(() => document.documentElement.scrollWidth)
  await expect(page.locator('[data-id="x"]')).toBeVisible()
  await expect(palette).toBeHidden()
  await expect(detail).toBeHidden()
  const full = (await canvas.boundingBox())!.width
  expect(full).toBeGreaterThan(300)

  // 部品の一覧を開いても, 図の幅は変わらず, 一覧は画面の中に収まる
  await page.getByRole('button', { name: '部品の一覧を開く' }).click()
  await expect(palette).toBeVisible()
  expect(await pageWidth()).toBeLessThanOrEqual(390)
  expect((await canvas.boundingBox())!.width).toBe(full)
  expect((await palette.boundingBox())!.width).toBeLessThan(full)

  // 一覧から置くと詳細が開き, 一覧は畳む (一度に開く欄は 1 つ)
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await expect(detail).toBeVisible()
  await expect(palette).toBeHidden()
  expect(await pageWidth()).toBeLessThanOrEqual(390)
  expect((await canvas.boundingBox())!.width).toBe(full)
  const box = (await detail.boundingBox())!
  expect(box.x + box.width).toBeLessThanOrEqual(390)
  // 開いた欄の畳むボタンは覆わない
  await expect(page.getByRole('button', { name: '詳細を畳む' })).toBeVisible()

  // 詳細を畳むと, 図は全て見える
  await page.getByRole('button', { name: '詳細を畳む' }).click()
  await expect(detail).toBeHidden()
  await expect(page.locator('[data-id="relu1"]')).toBeVisible()

  // 広い画面に戻すと, 左右の欄は図の横に並ぶ
  await page.setViewportSize({ width: 1280, height: 800 })
  await page.getByRole('button', { name: '部品の一覧を開く' }).click()
  await page.getByRole('button', { name: '詳細を開く' }).click()
  await expect(palette).toBeVisible()
  await expect(detail).toBeVisible()
  const wide = (await canvas.boundingBox())!
  expect(
    (await palette.boundingBox())!.x + (await palette.boundingBox())!.width,
  ).toBeLessThanOrEqual(wide.x + 1)
  expect((await detail.boundingBox())!.x).toBeGreaterThanOrEqual(wide.x + wide.width - 1)

  // 並べる幅から重ねる幅まで狭めると, 開いていた欄を両方とも畳む (図を覆わないため)
  await page.setViewportSize({ width: 390, height: 844 })
  await expect(palette).toBeHidden()
  await expect(detail).toBeHidden()
  expect(await pageWidth()).toBeLessThanOrEqual(390)
})

test('狭い 3 列で ② をたたんだまま直すところの行か / キーを押すと, 開くはずの欄が開く', async ({
  page,
}) => {
  page.on('dialog', (dialog) => void dialog.accept())
  // ウィンドウの幅は 1200px 以上なので, 左右の欄は両方とも開いた状態で始まる
  await page.setViewportSize({ width: 1280, height: 800 })
  const palette = page.getByRole('complementary', { name: '部品の一覧' })
  const detail = page.getByRole('complementary', { name: '詳細' })
  // 引数の足りない部品を置いて, ① の直すところに行を出す (下書きに残して読み込み直す)
  await openEditor(page)
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await expect(page.locator('[data-id="linear1"]')).toBeVisible()
  await page.waitForTimeout(1500)
  // ML-Studio のチュートリアルの欄を開いたときと同じく, ② の 3 列を 896px より狭める
  const reloadNarrow = async () => {
    await page.reload()
    await page.addStyleTag({ content: 'body { width: 800px }' })
    await expect(page.getByRole('button', { name: /^調整する/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
  }
  await reloadNarrow()
  await page.getByRole('button', { name: '下書きを開く' }).click()

  // ② をたたんだまま直すところの行を押すと, 詳細の欄が開く (部品の一覧は畳む)
  await decide(page)
    .getByRole('region', { name: '直すところ' })
    .getByRole('button', { name: /^linear1/ })
    .click({ timeout: 20_000 })
  await expect(page.locator('[data-overlay]')).toBeVisible()
  await expect(detail).toBeVisible()
  await expect(palette).toBeHidden()
  // 詳細の欄の最初の欄 (in_features) に移る
  await expect(detail.locator('[data-first-field] :is(input, select)').first()).toBeFocused()

  // ② をたたんだまま / を押すと, 部品の一覧が開いて探す欄に移る (詳細の欄は畳む)
  await reloadNarrow()
  await page.keyboard.press('/')
  await expect(page.locator('[data-overlay]')).toBeVisible()
  await expect(palette).toBeVisible()
  await expect(page.getByPlaceholder('部品を探す')).toBeFocused()
  await expect(detail).toBeHidden()

  // ② の見出しで開いたときは, これまでどおり両方を畳む (開いたままの欄が図を覆わないため)
  await reloadNarrow()
  await page.getByRole('button', { name: /^調整する/ }).click()
  await expect(page.locator('[data-overlay]')).toBeVisible()
  await expect(palette).toBeHidden()
  await expect(detail).toBeHidden()
})

test('部品のノードの出力ポートから線を引け, Delete で消すと 1 回で元に戻る', async ({ page }) => {
  await openEditor(page)
  // x → relu1 (線を引いて置く), 何も選ばずに relu2 を置く
  await page.locator('[data-id="x"]').click()
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await page.locator('.react-flow__pane').click({ position: { x: 5, y: 5 } })
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await expect(page.locator('.react-flow__edge')).toHaveCount(1)

  // relu1 の出力ポートから relu2 の入力ポートへドラッグ
  const from = page.locator('[data-id="relu1"] [data-handleid="out:out"]')
  const to = page.locator('[data-id="relu2"] [data-handleid="in:input"]')
  // 画面を送らずに済むよう, 両方のポートが見える所で, 測った位置から位置へマウスで引く
  // (dragTo は掴む前に画面を送り, 送った後の位置で他の要素に当たることがあるため).
  // ポートが図の端の近くにあると, 引き始めに図が自動で動くので, 先に全体を余白付きで収める
  await page.getByRole('button', { name: '全体に合わせる' }).click()
  await to.scrollIntoViewIfNeeded()
  await from.scrollIntoViewIfNeeded()
  // 置いたときの表示の移動が止まってから測る
  let start = (await from.boundingBox())!
  await expect(async () => {
    const now = (await from.boundingBox())!
    const moved = now.x !== start.x || now.y !== start.y
    start = now
    expect(moved).toBe(false)
  }).toPass({ intervals: [300] })
  const end = (await to.boundingBox())!
  await page.mouse.move(start.x + start.width / 2, start.y + start.height / 2)
  await page.mouse.down()
  await page.mouse.move(end.x + end.width / 2, end.y + end.height / 2, { steps: 5 })
  await page.mouse.up()
  await expect(page.locator('.react-flow__edge')).toHaveCount(2)

  // relu1 を Delete で消し, 1 回の元に戻すで線ごと戻る
  await page.locator('[data-id="relu1"]').click()
  await page.keyboard.press('Delete')
  await expect(page.locator('[data-id="relu1"]')).toHaveCount(0)
  await page.keyboard.press('ControlOrMeta+z')
  await expect(page.locator('[data-id="relu1"]')).toBeVisible()
  await expect(page.locator('.react-flow__edge')).toHaveCount(2)
})

test('注意のあるノードを全体の情報に出し, 別名で部品を探せる', async ({ page }) => {
  await openEditor(page)
  // 出力につながない層は注意 (選ばなくても全体の情報に出る)
  await page.locator('[data-id="x"]').click()
  // (別名 residual で op.Add. 入力元が 1 つだけの注意も出る)
  await page.getByPlaceholder('部品を探す').fill('residual')
  // 定義の確認の応答に add1 の項目が出たときの応答を受け取る
  const checked = page.waitForResponse(async (response) => {
    if (!response.url().includes('/check') || response.request().method() !== 'POST') return false
    const body = (await response.json()) as { issues: { node: string }[] }
    return body.issues.some((issue) => issue.node === 'add1')
  })
  await page.getByPlaceholder('部品を探す').press('Enter')
  await expect(page.locator('[data-id="add1"]')).toBeVisible()
  await page.locator('.react-flow__pane').click({ position: { x: 5, y: 5 } })
  const warnings = page.getByRole('region', { name: 'エラーと注意のあるノード' })
  await expect(warnings).toContainText('add1', { timeout: 20_000 })
  // add1 はエラーではなく注意 (注意の文は ML-ModelControl が決めるので写さず, 応答の重大度で確認する)
  const body = (await (await checked).json()) as { issues: { node: string; severity: string }[] }
  const found = body.issues.filter((issue) => issue.node === 'add1')
  expect(found.length).toBeGreaterThan(0)
  expect(found.map((issue) => issue.severity)).toEqual(found.map(() => 'warning'))
})

test('値を反映した後の欄の中の Ctrl+Z は, 定義を戻して欄にも出す', async ({ page }) => {
  await openEditor(page)
  await page.locator('[data-id="x"]').click()
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await page.getByLabel('in_features').fill('16')
  await page.getByLabel('in_features').press('Tab')
  await page.getByLabel('out_features').fill('4')
  await page.getByLabel('out_features').press('Enter')
  await expect(page.locator('[data-id="linear1"]')).toContainText('[4, 4]', { timeout: 20_000 })

  // out_features の欄にいたまま Ctrl+Z で, 定義も欄も 4 の前 (空) に戻る
  // (定義が戻ったことは, 必須の引数が無いエラーの数で確かめる)
  await page.keyboard.press('ControlOrMeta+z')
  await expect(page.getByLabel('out_features')).toHaveValue('')
  await expect(decide(page)).toContainText('エラー 1 件', { timeout: 20_000 })
  // やり直すと戻る
  await page.keyboard.press('ControlOrMeta+Shift+z')
  await expect(page.getByLabel('out_features')).toHaveValue('4')
})

test('キャンバスへ移るリンク, 欄の Esc でノードに戻る, ノードと線の読み上げの名前', async ({
  page,
}) => {
  await openEditor(page)
  await expect(page.locator('[data-id="x"]')).toBeVisible()
  // 「調整する」の見出しの次に, 上の操作と部品の一覧を飛ばしてキャンバスへ移るリンクがある
  await page.getByRole('button', { name: /^調整する/ }).focus()
  await page.keyboard.press('Tab')
  await expect(page.getByRole('link', { name: 'キャンバスへ移る' })).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page.locator('#canvas')).toBeFocused()

  await page.locator('[data-id="x"]').click()
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page.getByPlaceholder('部品を探す').press('Enter')
  // キーボードで置くと引数の最初の欄に移り, Esc でノードに戻る
  await expect(page.getByLabel('inplace')).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(page.locator('[data-id="relu1"]')).toBeFocused()
  await expect(page.locator('[data-id="relu1"]')).toHaveAttribute(
    'aria-label',
    /ノード relu1 \(nn\.ReLU\)/,
  )
  await expect(page.locator('.react-flow__edge').first()).toHaveAttribute(
    'aria-label',
    'x から relu1 の input への線',
  )
})

test('真偽値か null の引数は, 「-」と true, false, null から選ぶ', async ({ page }) => {
  await openEditor(page)
  await page.getByPlaceholder('部品を探す').fill('nn.Upsample')
  await page.getByPlaceholder('部品を探す').press('Enter')
  const field = page.getByLabel('align_corners')
  await expect(field).toHaveJSProperty('tagName', 'SELECT')
  await field.selectOption('true')
  await openFold(page, '詳しく見る')
  await page.getByRole('button', { name: 'YAML を見る' }).click()
  await expect(page.getByRole('dialog')).toContainText('align_corners: true')
})

test('保存していない定義は, 読み込み直した後に下書きから戻せる', async ({ page }) => {
  page.on('dialog', (dialog) => void dialog.accept())
  await openEditor(page)
  await page.locator('[data-id="x"]').click()
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await page.getByLabel('保存する名前').fill('e2e_draft')
  await page.getByLabel('保存する名前').press('Tab')
  // 下書きを残す間を待ってから読み込み直す
  await page.waitForTimeout(1500)
  await reloadEditor(page)
  await expect(page.locator('[data-id="relu1"]')).toHaveCount(0)
  await expect(page.getByRole('region', { name: '保存していない定義の下書き' })).toBeVisible()
  // 下書きには, まだ保存していない保存する名前も残る
  await expect(page.getByRole('region', { name: '保存していない定義の下書き' })).toContainText(
    'e2e_draft',
  )
  await page.getByRole('button', { name: '下書きを開く' }).click()
  await expect(page.locator('[data-id="relu1"]')).toBeVisible()
  await expect(page.getByRole('button', { name: '保存 *' })).toBeVisible()
  await expect(page.getByLabel('保存する名前')).toHaveValue('e2e_draft')

  // 戻した後の下書きにも名前が残り, 捨てると次は聞かない
  await page.waitForTimeout(1500)
  await reloadEditor(page)
  await expect(page.getByRole('region', { name: '保存していない定義の下書き' })).toContainText(
    'e2e_draft',
  )
  await page.getByRole('button', { name: '下書きを捨てる' }).click()
  await reloadEditor(page)
  await expect(page.locator('[data-id="x"]')).toBeVisible()
  await expect(page.getByRole('region', { name: '保存していない定義の下書き' })).toHaveCount(0)
})

test('別の問題の下書きは聞かず, 保存するとこの画面の下書きを消す', async ({ page }) => {
  page.on('dialog', (dialog) => void dialog.accept())
  await openEditor(page)
  // ML-Studio で選んだ問題の下書き (別の画面で書いたもの) の用意
  await page.evaluate(() => {
    const tab = 'other-tab:project:aaaaaaaaaaaa'
    window.localStorage.setItem(
      'ml-createarchitecture:drafts',
      JSON.stringify({
        [tab]: {
          spec: { format_version: 1, name: 'other', inputs: { x: { shape: [4, 16] } }, nodes: {} },
          fileName: 'e2e_other_problem',
          ownFile: null,
          project: 'aaaaaaaaaaaa',
          time: new Date().toISOString(),
          tab,
        },
      }),
    )
  })
  await reloadEditor(page)
  await expect(page.locator('[data-id="x"]')).toBeVisible()
  const banner = page.getByRole('region', { name: '保存していない定義の下書き' })
  await expect(banner).toHaveCount(0)

  // この画面の書きかけは帯に出す確認
  await page.locator('[data-id="x"]').click()
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await page.waitForTimeout(1500)
  await reloadEditor(page)
  await expect(banner).toContainText('model')
  await expect(banner).not.toContainText('e2e_other_problem')
  await banner.getByRole('button', { name: '下書きを開く' }).click()
  await expect(page.locator('[data-id="relu1"]')).toBeVisible()

  // 保存で帯を閉じ, 読み込み直しても聞かないことと, 別の問題の下書きが残ることの確認
  await page.getByLabel('保存する名前').fill('e2e_reopen')
  await page.getByRole('button', { name: '保存 *' }).click()
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()
  await page.waitForTimeout(1500)
  await reloadEditor(page)
  await expect(page.locator('[data-id="x"]')).toBeVisible()
  await expect(banner).toHaveCount(0)
  const left = await page.evaluate(() =>
    Object.values(
      JSON.parse(window.localStorage.getItem('ml-createarchitecture:drafts') ?? '{}') as Record<
        string,
        { fileName: string }
      >,
    ).map((draft) => draft.fileName),
  )
  expect(left).toEqual(['e2e_other_problem'])
})

test('新規にすると, 打った保存する名前は下書きにも欄にも残らない', async ({ page }) => {
  page.on('dialog', (dialog) => void dialog.accept())
  await openEditor(page)
  await page.getByLabel('保存する名前').fill('e2e_typed')
  await page.getByRole('button', { name: '新規' }).click()
  await expect(page.getByLabel('保存する名前')).toHaveValue('model')
  // 新規の後に編集して下書きを残し, 読み込み直す
  await page.locator('[data-id="x"]').click()
  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await page.waitForTimeout(1500)
  await reloadEditor(page)
  const banner = page.getByRole('region', { name: '保存していない定義の下書き' })
  await expect(banner).toContainText('model')
  await expect(banner).not.toContainText('e2e_typed')
  await page.getByRole('button', { name: '下書きを捨てる' }).click()
})

for (const width of [1280, 390]) {
  test(`幅 ${width} で, 使っていない入力を ① に出し, 押すとキャンバスで選んで見せる`, async ({
    page,
  }) => {
    await openEditor(page)
    const note = decide(page).getByRole('note', { name: '使われていない入力' })
    // 何も作っていない定義では出さない (x はまだどこにもつないでいない)
    await expect(page.locator('[data-id="x"]')).toBeVisible()
    await page.waitForTimeout(1500)
    await expect(note).toBeHidden()

    // x だけを出力までつなぎ, もう 1 つの入力をつながないでおく
    await page.locator('[data-id="x"]').click()
    await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
    await page.getByPlaceholder('部品を探す').press('Enter')
    await page.getByRole('button', { name: '出力', exact: true }).click()
    await expect(page.locator('.react-flow__edge')).toHaveCount(2)
    await page.getByRole('button', { name: '入力', exact: true }).click()
    await expect(note).toContainText('入力 input1 は使われていません。', { timeout: 20_000 })
    // 全体を見せてから, 入力の側 (一番左の x) を見せても枠に入らない所まで, 右へ離す
    const node = page.locator('.react-flow__node[data-id="input1"]')
    await page.locator('.react-flow__controls-fitview').click()
    await expect(node).toBeInViewport({ ratio: 0.99 })
    await page.waitForTimeout(500)
    const from = (await node.boundingBox())!
    const x = (await page.locator('.react-flow__node[data-id="x"]').boundingBox())!
    await page.mouse.move(from.x + 20, from.y + 20)
    await page.mouse.down()
    await page.mouse.move(x.x + 800, from.y + 20, { steps: 8 })
    await page.mouse.up()
    expect((await node.boundingBox())!.x).toBeGreaterThan(x.x + 600)

    // ② をたたんだ所から選ぶ
    await page.setViewportSize({ width, height: 844 })
    await page.getByRole('button', { name: /^調整する/ }).click()

    await note.getByRole('button', { name: 'input1 をキャンバスで選ぶ' }).click()
    await expect(node).toHaveClass(/(^| )selected( |$)/)
    // 左右の欄に覆われず, 画面の中で押せる所に出る
    await expect(node).toBeInViewport({ ratio: 0.99 })
    await node.click({ trial: true })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )

    // その入力を消すと, 注意も消える
    await page.keyboard.press('Delete')
    await expect(note).toBeHidden()
  })
}

test('左右の欄を畳んでもキャンバスが広がる', async ({ page }) => {
  await openEditor(page)
  await expect(page.locator('[data-id="x"]')).toBeVisible()
  const canvas = page.locator('main#canvas')
  const before = (await canvas.boundingBox())!.width
  await page.getByRole('button', { name: '部品の一覧を畳む' }).click()
  await page.getByRole('button', { name: '詳細を畳む' }).click()
  const after = (await canvas.boundingBox())!.width
  expect(after).toBeGreaterThan(before + 400)
  await expect(page.locator('[data-id="x"]')).toBeVisible()

  // 狭い画面で畳んで始めても, キャンバスは画面の幅
  await page.setViewportSize({ width: 1000, height: 700 })
  await reloadEditor(page)
  await expect(page.locator('[data-id="x"]')).toBeVisible()
  expect((await canvas.boundingBox())!.width).toBeGreaterThan(900)
})

test('入っていないライブラリの部品を含む例でも線を描き, Enter で置いた後は検索を消す', async ({
  page,
}) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^gcn_graph_classifier/ }).click()
  await expect(page.locator('[data-id="conv1"]')).toBeVisible()
  // conv1 へは x と edge_index の 2 本 (部品が使えなくても線は見える)
  await expect(page.locator('.react-flow__edge[data-testid*="conv1"]')).not.toHaveCount(0)
  expect(await page.locator('.react-flow__edge').count()).toBeGreaterThan(4)

  await page.getByPlaceholder('部品を探す').fill('nn.ReLU')
  await page.getByPlaceholder('部品を探す').press('Enter')
  await expect(page.getByPlaceholder('部品を探す')).toHaveValue('')
})

test('1024 px の幅でも上の操作は 1 行に収まる', async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 750 })
  await openEditor(page)
  await expect(page.locator('[data-id="x"]')).toBeVisible()
  // ② の上の操作のバーは 1 行で約 44px (下の余白を含む). 2 行に折り返すと 80px を超えるので,
  // 間の 64 を上限にする
  const bar = page.getByRole('button', { name: '新規', exact: true }).locator('..')
  expect((await bar.boundingBox())!.height).toBeLessThan(64)
})

test('ポートが 2 つの演算 (行列の積, 再パラメータ化) は, ポートごとに点と選択の欄を出す', async ({
  page,
}) => {
  await openEditor(page)
  await page.getByPlaceholder('部品を探す').fill('op.MatMul')
  await page
    .getByRole('button', { name: /^op\.MatMul/ })
    .first()
    .click()
  const matmul = page.locator('[data-id="matmul1"]')
  await expect(matmul.locator('[data-handleid="in:input"]')).toHaveCount(1)
  await expect(matmul.locator('[data-handleid="in:other"]')).toHaveCount(1)
  await expect(page.getByLabel(/^input/)).toBeVisible()
  await expect(page.getByLabel(/^other/)).toBeVisible()
})

test('全結合の出力を等分して, 平均と対数分散から潜在変数を引く', async ({ page }) => {
  await openEditor(page)

  // 全結合の層で 8 次元にして, 入力につなぐ
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page
    .getByRole('button', { name: /^nn\.Linear/ })
    .first()
    .click()
  await page.getByLabel('in_features').fill('16')
  await page.getByLabel('in_features').press('Enter')
  await page.getByLabel('out_features').fill('8')
  await page.getByLabel('out_features').press('Enter')
  await page.getByLabel(/^input/).selectOption('x')

  // 全結合を選んで等分の部品を 2 つ置く (前半 index 0 と後半 index 1)
  const placeChunk = async () => {
    await page.locator('[data-id="linear1"]').click()
    await page.getByPlaceholder('部品を探す').fill('op.Chunk')
    await page
      .getByRole('button', { name: /^op\.Chunk/ })
      .first()
      .click()
  }
  await placeChunk()
  await expect(page.locator('[data-id="chunk1"]')).toBeVisible()
  await placeChunk()
  await expect(page.locator('[data-id="chunk2"]')).toBeVisible()
  await page.getByLabel('index', { exact: true }).fill('1')
  await page.getByLabel('index', { exact: true }).press('Enter')

  // 前半を選んで再パラメータ化を置くと mu につながり, logvar は選択の欄でつなぐ
  await page.locator('[data-id="chunk1"]').click()
  await page.getByPlaceholder('部品を探す').fill('op.Reparameterize')
  await page
    .getByRole('button', { name: /^op\.Reparameterize/ })
    .first()
    .click()
  const node = page.locator('[data-id="reparameterize1"]')
  await expect(node.locator('[data-handleid="in:mu"]')).toHaveCount(1)
  await expect(node.locator('[data-handleid="in:logvar"]')).toHaveCount(1)
  await expect(page.getByLabel(/^mu/)).toHaveValue('chunk1')
  await page.getByLabel(/^logvar/).selectOption('chunk2')
  await page.getByRole('button', { name: '出力', exact: true }).click()
  await page.getByLabel(/入力元/).selectOption('reparameterize1')

  // 等分した半分 (4 次元) の形が出て, エラーが無い
  await expect(page.locator('.react-flow__edge')).toHaveCount(6)
  await expect(node).toContainText('[4, 4]', { timeout: 20_000 })
  await expect(page.locator('[data-id="chunk2"]')).toContainText('[4, 4]')
  await expect(decide(page)).toContainText('パラメータ数 136')
  await expect(decide(page)).toContainText('エラー 0 件')
})

test('VAE のテンプレートを開くと, エラー 0 件で形とパラメータ数が出る', async ({ page }) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く', exact: true }).click()
  // 例のボタンの名前は例の名前だけで, 数行の説明はボタンの説明として読む
  const example = page.getByRole('button', { name: 'vae', exact: true })
  await expect(example).toHaveAccessibleDescription(/^VAE/)
  await example.click()

  // エラー 0 件は確認の結果が届く前にも出るので, 例に固有の値を先に待つ
  await expect(page.locator('[data-id="z"]')).toContainText('[8, 8]', { timeout: 20_000 })
  await expect(page.locator('[data-id="dec2"]')).toContainText('[8, 16]')
  await expect(decide(page)).toContainText('パラメータ数 1.9K')
  await expect(decide(page)).toContainText('エラー 0 件')
})

test('再パラメータ化のノードは, ポートの説明を詳細の入力元とノードのポートに出す', async ({
  page,
}) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く', exact: true }).click()
  await page.getByRole('button', { name: /^vae/ }).click()
  const node = page.locator('[data-id="z"]')
  await expect(node).toContainText('[8, 8]', { timeout: 20_000 })

  // ノードのポートの行は, マウスを重ねるとポートの説明を出す
  await expect(node.getByTitle('mu: 平均')).toHaveCount(1)
  await expect(node.getByTitle(/^logvar: 対数分散/)).toHaveCount(1)

  // 詳細の入力元は, ポートの説明を欄の下に出し, 欄の説明として読み上げる
  // (ノードの真ん中はポートの点の近くなので, 名前の所を押して選ぶ)
  await node.getByText('z', { exact: true }).click()
  const details = page.getByRole('complementary', { name: '詳細' })
  await expect(details.getByRole('combobox', { name: /^mu/ })).toHaveAccessibleDescription('平均')
  await expect(details.getByRole('combobox', { name: /^logvar/ })).toHaveAccessibleDescription(
    /^対数分散/,
  )
  await expect(details.getByText('平均', { exact: true })).toBeVisible()
  await expect(details.getByText(/^対数分散/)).toBeVisible()
})

test('学習済みの重みを読むノードは, ライセンスと読めなかったことを警告として出す', async ({
  page,
}) => {
  // E2E テストはネットワークを使わない設定で起動するので, 配布元は読めない
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^bert_classifier/ }).click()
  await page.locator('[data-id="bert"]').click()
  const license = page.getByRole('region', { name: '学習済みの重みのライセンス' })
  await expect(license).toContainText('警告: 商用で使えるか分からない', { timeout: 20_000 })
  await expect(license.getByRole('status')).toContainText('ネットワークを使わない設定')
  await expect(license).toContainText('重みをコピーせず、出どころの名前とバージョンから読む')
  // 配布元で確かめられないので, 表示の義務は原文で確かめる案内 (大きさは分からないので出さない)
  await expect(license).toContainText('配布元の条件を原文で確認し、求められる表示をする。')
  await expect(license).toContainText('出どころの表記')
  await expect(license).not.toContainText('重みの大きさ')

  // 重みを読まない設定にすると, 読まないと出す
  await page.getByLabel('pretrained', { exact: true }).uncheck()
  await expect(license).toContainText('今の引数では学習済みの重みを読みません')

  // 重みを読まない部品には欄を出さない
  await page.locator('[data-id="head"]').click()
  await expect(page.getByRole('region', { name: '学習済みの重みのライセンス' })).toHaveCount(0)
})

test('同梱の例を開く前に, 学習済みの重みのライセンスと引き継ぐことが出る', async ({ page }) => {
  // E2E テストはネットワークを使わない設定で起動するので, ライセンスは分からないと出る
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  const dialog = page.getByRole('dialog', { name: '定義を開く' })
  const bert = dialog.getByRole('region', { name: 'bert の学習済みの重み' })
  await expect(bert).toContainText('警告: 商用で使えるか分からない', { timeout: 20_000 })
  await expect(bert.getByText('分からない', { exact: true })).toBeVisible()
  await expect(bert).toContainText('微調整したモデルは、元の重みのライセンスを引き継ぎます。')
  // 開く前に見る分だけ (推論パッケージの扱いなどは置いた後の詳細で見る)
  await expect(bert).not.toContainText('推論パッケージ')
  // 本体を backbone と呼ぶ学習済みの重みの例は 12 (torchvision と Hugging Face の
  // それぞれで画像の分類と回帰, 音声の分類, 時間の区間の 6 つと, 層を選ぶ
  // 画像, 音声, 文の分類と回帰の 6 つ)
  await expect(dialog.getByRole('region', { name: 'backbone の学習済みの重み' })).toHaveCount(12)
  // 重みを読まない例には出さない
  const cnn = dialog.getByRole('listitem').filter({ hasText: /^cnn_classifier/ })
  await expect(cnn.getByRole('region')).toHaveCount(0)
})

test('パラメータの状態: 凍結, 零初期化, 共有, 外部の重みを欄で書き, 読んだ数を出す', async ({
  page,
}) => {
  await openEditor(page)

  // 全結合 (16 → 4) を置いて入力と出力につなぐ
  await page.getByPlaceholder('部品を探す').fill('nn.Linear')
  await page
    .getByRole('button', { name: /^nn\.Linear/ })
    .first()
    .click()
  await page.getByLabel('in_features').fill('16')
  await page.getByLabel('in_features').press('Enter')
  await page.getByLabel('out_features').fill('4')
  await page.getByLabel('out_features').press('Enter')
  await page.getByLabel(/^input/).selectOption('x')
  await page.getByRole('button', { name: '出力' }).click()
  await page.getByLabel(/入力元/).selectOption('linear1')
  await expect(decide(page)).toContainText('エラー 0 件', { timeout: 20_000 })

  // 凍結と零初期化 (名前を選ぶ)
  await page.locator('[data-id="linear1"]').click()
  const state = page.getByRole('group', { name: 'パラメータの状態' })
  await state.getByLabel('学習する').uncheck()
  await state.getByLabel('ゼロ初期化 (zero_init)').selectOption('names')
  await state.getByLabel(/0 にするパラメータの名前/).fill('bias')
  await state.getByLabel(/0 にするパラメータの名前/).press('Enter')

  // 外部の重み: ファイルと前置きの付け替え
  await state.getByLabel('外部の重み (weights)').selectOption('path')
  await state.getByLabel(/ファイルのパス/).fill('e2e_base.pt')
  await state.getByLabel(/ファイルのパス/).press('Enter')
  await state.getByRole('button', { name: '付け替えを足す' }).click()
  const rule = state.getByRole('group', { name: '付け替え 1' })
  await rule.getByLabel(/^接頭辞/).fill('model.fc.')
  await rule.getByLabel(/^接頭辞/).press('Enter')

  // 既定 (strict) では, ファイルに無い bias で止まると出す
  await state.getByRole('button', { name: '重みを読んで確認する' }).click()
  await expect(state.getByRole('alert')).toContainText('strict: false', { timeout: 20_000 })

  // strict を外すと, 読み込み済み / 形の不一致 / ファイルに無い / 未使用の重みの数
  await state.getByLabel(/合わない重みがあれば止める/).uncheck()
  await state.getByRole('button', { name: '重みを読んで確認する' }).click()
  const report = state.getByRole('status', { name: '重みの読み込みの報告' })
  await expect(report).toContainText('linear1', { timeout: 20_000 })
  await expect(report.locator('[data-count="読み込み済み"]')).toHaveText('1')
  await expect(report.locator('[data-count="形の不一致"]')).toHaveText('0')
  await expect(report.locator('[data-count="ファイルに無い"]')).toHaveText('1')
  await expect(report.locator('[data-count="未使用"]')).toHaveText('1')
  // ライセンスを書く前は, 出どころが分からないとだけ出し, 使う人の記載の印は付けない
  await expect(report).toContainText('商用で使えるか分からない')
  await expect(report).not.toContainText('使う人の記載による')

  // 手元のファイルの重みに書いたライセンスは, 使う人の記載による分類として出す
  await state.getByLabel(/^ライセンス/).fill('apache-2.0')
  await state.getByLabel(/^ライセンス/).press('Enter')
  await state.getByRole('button', { name: '重みを読んで確認する' }).click()
  await expect(report).toContainText('使う人の記載による', { timeout: 20_000 })
  await expect(report).toContainText('ライセンス: apache-2.0')

  // 2 つ目の全結合でノード全体を共有すると, 他の状態の欄は出さない
  await page.locator('[data-id="linear1"]').click()
  await page.keyboard.press('Control+d')
  await page.locator('[data-id="linear2"]').click()
  const second = page.getByRole('group', { name: 'パラメータの状態' })
  await second.getByLabel('重みの共有 (share)').selectOption('node')
  await expect(second.getByLabel(/共有元のノード/)).toHaveValue('linear1')
  await expect(second.getByLabel('学習する')).toHaveCount(0)
  // (複製で写した凍結と外部の重みは外れ, エラー無し)
  await expect(decide(page)).toContainText('エラー 0 件', { timeout: 20_000 })

  // 共有元の名前を変えると, 共有の値も書き換わり, YAML はバージョン 2
  await page.locator('[data-id="linear1"]').click()
  await page.locator('[data-name-field]').fill('base')
  await page.locator('[data-name-field]').press('Enter')
  await openFold(page, '詳しく見る')
  await page.getByRole('button', { name: 'YAML を見る' }).click()
  const yaml = page.getByRole('dialog')
  await expect(yaml).toContainText('format_version: 2')
  await expect(yaml).toContainText('train: false')
  await expect(yaml).toContainText('zero_init:')
  await expect(yaml).toContainText('share: base')
  await expect(yaml).toContainText('license: apache-2.0')
  await page.keyboard.press('Escape')

  // つないでいない複製を消して保存し, 新規 (バージョン 1) の定義に部分モデルと
  // して写しても読める (凍結などを持つのでバージョンを 2 に)
  await page.locator('[data-id="linear2"]').click()
  await page.keyboard.press('Delete')
  await expect(page.locator('[data-id="linear2"]')).toHaveCount(0)
  page.on('dialog', (dialog) => void dialog.accept())
  await page.getByLabel('保存する名前').fill('e2e_state')
  await page.getByRole('button', { name: /^保存/ }).click()
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()
  await page.getByRole('button', { name: '新規' }).click()
  await page.getByRole('button', { name: '別の定義を部品にする' }).click()
  await page.getByRole('button', { name: /^e2e_state/ }).click()
  const unit = page.getByRole('button', { name: /^sub\.e2e_state/ })
  await expect(unit).toBeVisible()
  // (写しただけで, 部品を置く前からバージョン 1 のエラーにならない)
  await expect(page.locator('aside[aria-label="詳細"]')).toContainText('パラメータ数', {
    timeout: 20_000,
  })
  await page.waitForTimeout(1500)
  await expect(page.locator('aside[aria-label="詳細"]')).not.toContainText('format_version')
  await unit.click()
  await page.getByLabel(/^x/).selectOption('x')
  await page.getByRole('button', { name: '出力', exact: true }).click()
  await page.getByLabel(/入力元/).selectOption('e2e_state1')
  await expect(page.locator('[data-id="e2e_state1"]')).toContainText('[4, 4]', {
    timeout: 20_000,
  })
  await expect(decide(page)).toContainText('エラー 0 件')
})

test('部品を受け取る引数に部品と引数を書くと, バージョン 3 で保存して組み立てられる', async ({
  page,
}) => {
  await openEditor(page)
  await page.getByPlaceholder('部品を探す').fill('nn.TransformerEncoder')
  await page.getByRole('button', { name: /^nn\.TransformerEncoder(?!Layer)/ }).click()
  await page.getByLabel(/^src( \*)?$/).selectOption('x')
  await page.getByRole('button', { name: '出力' }).click()
  await page.getByLabel(/入力元/).selectOption('transformerencoder1')

  // 候補の部品を選び, その引数を入れ子の欄に書く
  await page.locator('[data-id="transformerencoder1"]').click()
  const layer = page.getByLabel(/^encoder_layer/)
  await expect(layer.locator('optgroup[label="候補"] option')).toHaveText([
    'nn.TransformerEncoderLayer',
  ])
  await layer.selectOption('nn.TransformerEncoderLayer')
  const inner = page.getByRole('group', { name: /encoder_layer の引数/ })
  await inner.getByLabel(/^d_model/).fill('16')
  await inner.getByLabel(/^d_model/).press('Enter')
  await inner.getByLabel(/^nhead/).fill('4')
  await inner.getByLabel(/^nhead/).press('Enter')
  await page.getByLabel(/^num_layers/).fill('2')
  await page.getByLabel(/^num_layers/).press('Enter')

  // 形の推定まで通り (組み立てられ), YAML はバージョン 3
  await expect(page.locator('[data-id="transformerencoder1"]')).toContainText('[4, 16]', {
    timeout: 20_000,
  })
  await expect(decide(page)).toContainText('エラー 0 件')
  await openFold(page, '詳しく見る')
  await page.getByRole('button', { name: 'YAML を見る' }).click()
  const yaml = page.getByRole('dialog')
  await expect(yaml).toContainText('format_version: 3')
  await expect(yaml).toContainText('unit: nn.TransformerEncoderLayer')
  await page.keyboard.press('Escape')

  // 保存したファイルもバージョン 3 で, 開き直すと入れ子の引数が欄に戻る
  page.on('dialog', (dialog) => void dialog.accept())
  await page.getByLabel('保存する名前').fill('e2e_unit')
  await page.getByRole('button', { name: /^保存/ }).click()
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()
  const file = fileURLToPath(new URL('.work/home/models/e2e_unit.yaml', import.meta.url))
  expect(readFileSync(file, 'utf-8')).toContain('format_version: 3')
  await page.getByRole('button', { name: '新規' }).click()
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^e2e_unit \d/ }).click()
  await page.locator('[data-id="transformerencoder1"]').click()
  await expect(page.getByLabel(/^encoder_layer/)).toHaveValue('nn.TransformerEncoderLayer')
  await expect(
    page.getByRole('group', { name: /encoder_layer の引数/ }).getByLabel(/^d_model/),
  ).toHaveValue('16')
})
