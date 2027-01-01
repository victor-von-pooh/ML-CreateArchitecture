import { existsSync, readFileSync, rmSync } from 'node:fs'
import { basename } from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, test, type Dialog, type Locator, type Page } from '@playwright/test'

import { decide, openEditor, reloadEditor } from './panes.ts'

// e2e/serve.sh が ML-EDA と ML-Quest で作った, 書き出したデータセット (3 列の
// 3 クラスの分類) と学習のプロジェクトの骨組み
const dataset = fileURLToPath(new URL('.work/dataset', import.meta.url))
// 灰色の画像と背景を含む 3 クラスの領域のファイルの組 (バージョン 3. 高さと幅は決まらない)
const masks = fileURLToPath(new URL('.work/masks', import.meta.url))
// 128 点の観測の点群から 64 点の点群を当てるファイルの組 (バージョン 2)
const clouds = fileURLToPath(new URL('.work/clouds', import.meta.url))
// 8 × 8 の 1 チャンネルの場から 12 × 16 の 2 チャンネルの場を当てる数値の配列のデータセット
const arrays = fileURLToPath(new URL('.work/arrays', import.meta.url))
const project = fileURLToPath(new URL('.work/project', import.meta.url))
const modelFile = `${project}/models/model.yaml`
// 役割に合うテンプレート (two_tower_retrieval) のある問題の設定のプロジェクト
const rankProject = fileURLToPath(new URL('.work/rank_project', import.meta.url))
// 異常の検知 (自己符号化器) の問題の設定のプロジェクト (記録の場所に, 学習に使う 3 列と
// 異常の行にだけ目印のある正解の列の, 異常の検知の表がある)
const anomalyProject = fileURLToPath(new URL('.work/anomaly_project', import.meta.url))
// 効果の見積もりの問題の設定のプロジェクト (記録の場所に, 効果の見積もりに使う 2 列と処置の列
// と結果の列の, 介入の記録の表がある)
const upliftProject = fileURLToPath(new URL('.work/uplift_project', import.meta.url))
// 価格の最適化の問題の設定のプロジェクト (記録の場所に, 特徴の 2 列と値段の列と, 売れた数,
// 原価, 商品の id の列の, 値段を変えた記録の表がある)
const priceProject = fileURLToPath(new URL('.work/price_project', import.meta.url))
// 需要の予測と発注の問題の設定のプロジェクト (記録の場所に, 学習に使う 5 列と, 売れた数,
// 商品の id, 日付, 在庫の数の列の, 需要の記録の表がある. 学習の設定の学ぶ水準は 4 つ)
const demandProject = fileURLToPath(new URL('.work/demand_project', import.meta.url))

// 前の問題のモデルの定義を引き継ぐ, 列が 1 つ増えた次の問題のプロジェクトと, 問題の保存場所
const carriedProject = fileURLToPath(new URL('.work/carried_c1c1c1c1c1c1', import.meta.url))
const problems = fileURLToPath(new URL('.work/pathfinder/problems', import.meta.url))

// プロジェクトへの保存は 2 回目に上書きを確かめるので, 書いた順に実行
test.describe.configure({ mode: 'serial' })

// このファイルのテストがプロジェクトに書くモデルの定義
const written = [
  ...[
    'model.yaml',
    'e2e_candidate.yaml',
    'e2e_picked.yaml',
    'e2e_from_run.yaml',
    'e2e_narrow.yaml',
    'e2e_remembered.yaml',
  ].map((name) => `${project}/models/${name}`),
  ...[anomalyProject, upliftProject, priceProject, demandProject, rankProject, carriedProject].map(
    (place) => `${place}/models/model.yaml`,
  ),
]

// 書く前の形から始める (直列のテストの再試行は最初のテストからやり直すが,
// 前の試行が書いたファイルは残り, 「まだ無い」の確認が別のエラーで落ちるため)
test.beforeAll(() => {
  for (const file of written) rmSync(file, { force: true })
})

/** データセットと学習のプロジェクトのダイアログを開く */
async function openDialog(page: Page) {
  await page.getByRole('button', { name: 'データセットと学習のプロジェクト' }).click()
  return page.getByRole('dialog', { name: 'データセットと学習のプロジェクト' })
}

/**
 * データセットと入力の形が合わない定義は, 「この場所に保存」を押せず, 理由を出して書かないことを確かめる
 * (学習が失敗すると分かっている定義を保存させないため)
 */
async function expectBlocked(dialog: Locator, file: string) {
  const button = dialog
    .getByRole('region', { name: '学習のプロジェクトに保存' })
    .getByRole('group', { name: '保存先' })
    .getByRole('button', { name: 'この場所に保存' })
  // データセットの入力を読んでから比べるので, 読み込みを待つ (読んでいる間は別の理由で押せない)
  await expect(button).toHaveAccessibleDescription(
    'データセットと入力の形が合わないので、このまま保存すると学習が失敗します。先に「入力と出力を作る」を押してください。',
    { timeout: 20_000 },
  )
  await expect(button).toBeDisabled()
  // 入力と出力を作る手順に, 合わないことを出す
  await expect(
    dialog.getByRole('region', { name: 'データセットから入力と出力を作る' }),
  ).toContainText('今の定義の入力の形が、データセットと合いません。')
  expect(existsSync(file)).toBe(false)
}

/**
 * データセットから作った定義を学習のプロジェクトに保存すると, 合わない所を出さずに書く
 * (overwrite は既に書いた定義があり, 上書きを確かめる場合)
 */
async function expectSaved(page: Page, dialog: Locator, file: string, overwrite = false) {
  const save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  // 上書きは画面の注意で知らせるので, ブラウザの確認ダイアログは出さない (確認は 1 回)
  let asked = ''
  const ask = (confirm: Dialog) => {
    asked = confirm.message()
    void confirm.dismiss()
  }
  page.once('dialog', ask)
  // 上書きすることは保存先の下の注意で知らせる (今保存したファイルなら, その旨の文)
  if (overwrite) {
    await expect(save.getByRole('group', { name: '保存先' })).toContainText(
      /既にファイルがあります|今保存したファイルがあります/,
    )
  }
  await save
    .getByRole('group', { name: '保存先' })
    .getByRole('button', { name: 'この場所に保存' })
    .click()
  // 画面の文は短いパス (ホームの下は ~) なので, 全体のパスは title で確かめる
  await expect(save.getByRole('status')).toContainText(`/${basename(file)} に保存しました`)
  await expect(save.getByRole('status')).toHaveAttribute('title', file)
  await expect(
    save.getByRole('region', { name: '学習スクリプトのテンプレートに合わない所' }),
  ).toHaveCount(0)
  page.off('dialog', ask)
  expect(asked).toBe('')
}

test('データセットから入力と出力を作ると, エラー無しで形が出る', async ({ page }) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const section = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await section.getByLabel('データセットのフォルダ').fill(dataset)
  await section.getByRole('button', { name: '入力と出力を作る' }).click()

  // 入れた結果 (入力の形, 出す値の数, 置いた head) をダイアログに出す
  const result = section.getByRole('status')
  await expect(result).toContainText('入力 x [4, 3]')
  await expect(result).toContainText('クラス 3、出力の値の数 3')
  await expect(result).toContainText('全結合の head (出力の値 3 個) を置き')
  await expect(result).toContainText(
    'このまま保存して学習できます。層を足すときは、「調整する」を開いて左の一覧から部品を置き',
  )
  await dialog.getByRole('button', { name: '閉じる' }).click()

  // 部品の無い定義に head が置かれ, 形の推定で [4, 3] が出る
  await expect(page.locator('[data-id="head"]')).toContainText('[4, 3]', { timeout: 20_000 })
  await expect(decide(page)).toContainText('エラー 0 件')

  // 元に戻すで, 入れる前 (部品の無い定義) に戻る
  await page.getByRole('button', { name: '元に戻す' }).click()
  await expect(page.locator('[data-id="head"]')).toHaveCount(0)
})

test('表の分類のテンプレート mlp に表のデータセットを入れると, fc1 の in_features と head の out_features が合う', async ({
  page,
}) => {
  // 同梱の mlp (入力 16 列, 3 クラス) を開き, 3 列の 3 クラスの表を入れる
  await openEditor(page)
  await page.getByRole('button', { name: '開く' }).click()
  await page.getByRole('button', { name: /^mlp/ }).click()
  await expect(page.locator('[data-id="fc1"]')).toBeVisible()
  const dialog = await openDialog(page)
  const section = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await section.getByLabel('データセットのフォルダ').fill(dataset)
  await section.getByRole('button', { name: '入力と出力を作る' }).click()
  await expect(section.getByRole('status')).toContainText('入力 x [4, 3]')
  await dialog.getByRole('button', { name: '閉じる' }).click()

  // 入力に直につながる fc1 は列の数, 出力の手前の head はクラスの数になる
  await expect(page.locator('[data-id="head"]')).toContainText('[4, 3]', { timeout: 20_000 })
  await expect(decide(page)).toContainText('エラー 0 件')
  await page.locator('[data-id="fc1"]').click()
  await expect(page.getByLabel('in_features')).toHaveValue('3')
  await page.locator('[data-id="head"]').click()
  await expect(page.getByLabel('out_features')).toHaveValue('3')
})

test('同梱の U-Net の例を, ファイルの組のデータセットのチャンネルとクラスの数に合わせる', async ({
  page,
}) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く', exact: true }).click()
  await page.getByRole('button', { name: 'unet_segmentation', exact: true }).click()
  await expect(page.locator('[data-id="head"]')).toContainText('[4, 2, 32, 32]', {
    timeout: 20_000,
  })

  const dialog = await openDialog(page)
  const section = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await section.getByLabel('データセットのフォルダ').fill(masks)
  await section.getByRole('button', { name: '入力と出力を作る' }).click()

  // チャンネルは 1, 決まらない高さと幅は例の 32 のまま, クラスは背景を含む 3
  const result = section.getByRole('status')
  await expect(result).toContainText('入力 image [4, 1, ?, ?]')
  await expect(result).toContainText('正解 mask (領域)、クラス 3、出力の値の数 3')
  await expect(result).toContainText(
    '定義がテンプレート unet_segmentation のままなので、データに合わせる引数をテンプレートの書き換え',
  )
  await expect(result).toContainText(
    'テンプレートの引数 channels (チャンネル数) を 3 から 1 にしました (入力 image の形の 2 番目、enc1a の in_channels)',
  )
  await expect(result).toContainText(
    'テンプレートの引数 classes (クラス数) を 2 から 3 にしました (head の out_channels)',
  )
  await dialog.getByRole('button', { name: '閉じる' }).click()
  await expect(page.locator('[data-id="head"]')).toContainText('[4, 3, 32, 32]', {
    timeout: 20_000,
  })
  await expect(decide(page)).toContainText('エラー 0 件')
})

test('同梱の点群の例を, ファイルの組のデータセットの入力の点の数と出す点の数に合わせる', async ({
  page,
}) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く', exact: true }).click()
  await page.getByRole('button', { name: 'point_cloud_predictor', exact: true }).click()
  await expect(page.locator('[data-id="cloud"]')).toContainText('[4, 256, 3]', {
    timeout: 20_000,
  })

  const dialog = await openDialog(page)
  const section = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await section.getByLabel('データセットのフォルダ').fill(clouds)
  await section.getByRole('button', { name: '入力と出力を作る' }).click()

  // 入力の点の数 128 と出す点の数 64 を, テンプレートの書き換えで関わる場所にそろえて入れる
  const result = section.getByRole('status')
  await expect(result).toContainText('入力 observed [4, 128, 3]')
  await expect(result).toContainText(
    '定義がテンプレート point_cloud_predictor のままなので、データに合わせる引数をテンプレートの書き換え',
  )
  await expect(result).toContainText(
    'テンプレートの引数 points_in (入力の点の数) を 512 から 128 にしました (入力 observed の形の 2 番目)',
  )
  await expect(result).toContainText(
    'テンプレートの引数 points_out (出す点の数) を 256 から 64 にしました (decode2 の out_features (× 3)、cloud の shape の 1 番目)',
  )
  await dialog.getByRole('button', { name: '閉じる' }).click()
  await expect(page.locator('[data-id="cloud"]')).toContainText('[4, 64, 3]', {
    timeout: 20_000,
  })
  await expect(decide(page)).toContainText('エラー 0 件')

  // 入れた後のテンプレートにも, 入れ直せる (今の値をテンプレートの引数として読む)
  const again = await openDialog(page)
  const retry = again.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await retry.getByLabel('データセットのフォルダ').fill(clouds)
  await retry.getByRole('button', { name: '入力と出力を作る' }).click()
  await expect(retry.getByRole('status')).toContainText(
    'テンプレートの引数 points_out (出す点の数) は 64 のままです',
  )
  await again.getByRole('button', { name: '閉じる' }).click()
})

test('同梱の数値の配列の例を, 数値の配列のデータセットのチャンネル数と出す配列の大きさに合わせる', async ({
  page,
}) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く', exact: true }).click()
  await page.getByRole('button', { name: 'field_to_field_2d', exact: true }).click()
  await expect(page.locator('[data-id="head"]')).toContainText('[4, 1, 32, 32]', {
    timeout: 20_000,
  })

  const dialog = await openDialog(page)
  const section = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await section.getByLabel('データセットのフォルダ').fill(arrays)
  await section.getByRole('button', { name: '入力と出力を作る' }).click()

  // 入力の形と正解の形を伝え, 出すチャンネル数と高さと幅をテンプレートの書き換えで関わる場所にそろえて入れる
  const result = section.getByRole('status')
  await expect(result).toContainText('入力 x [4, 1, 8, 8]')
  await expect(result).toContainText('正解の形 [2, 12, 16]')
  await expect(result).toContainText(
    'テンプレートの引数 channels_out (出すチャンネル数) を 1 から 2 にしました (head の out_channels、skip の out_channels)',
  )
  await expect(result).toContainText(
    'テンプレートの引数 height (出す配列の高さ) を 32 から 12 にしました (up1 の size の 1 番目、up2 の size の 1 番目、up3 の size の 1 番目、up_x の size の 1 番目)',
  )
  await expect(result).toContainText(
    'テンプレートの引数 width (出す配列の幅) を 32 から 16 にしました',
  )
  await dialog.getByRole('button', { name: '閉じる' }).click()
  await expect(page.locator('[data-id="head"]')).toContainText('[4, 2, 12, 16]', {
    timeout: 20_000,
  })
  await expect(decide(page)).toContainText('エラー 0 件')
})

test('同梱の拡散の例に表のデータセットを入れると, 残す時刻の入力のバッチをそろえて形が出る', async ({
  page,
}) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く', exact: true }).click()
  await page.getByRole('button', { name: 'diffusion_denoiser', exact: true }).click()
  await expect(page.locator('[data-id="head"]')).toContainText('[8, 16]', { timeout: 20_000 })

  const dialog = await openDialog(page)
  const section = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await section.getByLabel('データセットのフォルダ').fill(dataset)
  await section.getByRole('button', { name: '入力と出力を作る' }).click()

  // データセットに無い時刻の入力 t は残し, バッチの次元を x と同じ例の大きさ 4 にする
  const result = section.getByRole('status')
  await expect(result).toContainText('入力 x [4, 3]')
  await expect(result).toContainText(
    '入力 t はデータセットにありませんが、つないでいるので残しました。最初の次元 (バッチ) は例の大きさ 4 にしました ([4])',
  )
  await expect(result).toContainText(
    '定義がテンプレート diffusion_denoiser のままなので、データに合わせる引数をテンプレートの書き換え',
  )
  await expect(result).toContainText(
    'テンプレートの引数 features (学習に使う列の数) を 16 から 3 にしました (入力 x の形の 2 番目、x_fc の in_features、head の out_features)',
  )
  await expect(result).toContainText(
    'データセットが決める出力の値の数 3 は使っていません。テンプレート diffusion_denoiser の出力の大きさは、テンプレートの決まりに従います。',
  )
  await dialog.getByRole('button', { name: '閉じる' }).click()

  // x_fc と t_act の和 (add) が通り, 出力 noise のつなぎ元 head が [4, 3] になる
  await expect(page.locator('[data-id="head"]')).toContainText('[4, 3]', { timeout: 20_000 })
  await expect(decide(page)).toContainText('エラー 0 件')
})

test('データセットでない場所は, 理由を出して定義を変えない', async ({ page }) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const section = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await section.getByLabel('データセットのフォルダ').fill(project)
  await section.getByRole('button', { name: '入力と出力を作る' }).click()
  await expect(section.getByRole('alert')).toContainText('dataset.yaml がありません')
})

test('学習のプロジェクトに保存すると, 学習のスクリプトが読む場所に書き, 2 回目は上書きを確かめる', async ({
  page,
}) => {
  await openEditor(page)
  let dialog = await openDialog(page)
  const data = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await data.getByLabel('データセットのフォルダ').fill(dataset)
  await data.getByRole('button', { name: '入力と出力を作る' }).click()
  await expect(data.getByRole('status')).toContainText('出力の値の数 3')

  // 保存先を確かめる (骨組みの config の model.spec の場所)
  let save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await save.getByLabel('学習のプロジェクトか問題').fill(project)
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  let target = save.getByRole('group', { name: '保存先' })
  await expect(target).toContainText('models/model.yaml')
  await expect(target).not.toContainText('既にファイルがあります')

  // 保存すると知らせ, ファイルに head の出す値が書かれる
  await target.getByRole('button', { name: 'この場所に保存' }).click()
  await expect(save.getByRole('status')).toContainText('models/model.yaml に保存しました')
  expect(readFileSync(modelFile, 'utf-8')).toContain('out_features: 3')
  await dialog.getByRole('button', { name: '閉じる' }).click()

  // 開き直すと前に確かめたプロジェクトの場所を保存していて, 既にあると出す.
  // 上書きの確認に答えてから書く
  dialog = await openDialog(page)
  save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await expect(save.getByLabel('学習のプロジェクトか問題')).toHaveValue(project)
  await expect(
    dialog
      .getByRole('region', { name: 'データセットから入力と出力を作る' })
      .getByLabel('データセットのフォルダ'),
  ).toHaveValue(dataset)
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  target = save.getByRole('group', { name: '保存先' })
  await expect(target).toContainText('既にファイルがあります')
  // 画面の注意で知らせたので, ブラウザの確認ダイアログは出さずに保存する
  let asked = ''
  const ask = (confirm: Dialog) => {
    asked = confirm.message()
    void confirm.dismiss()
  }
  page.once('dialog', ask)
  await target.getByRole('button', { name: 'この場所に保存' }).click()
  await expect(save.getByRole('status')).toContainText('に保存しました')
  page.off('dialog', ask)
  expect(asked).toBe('')
})

test('名前を変えて学習のプロジェクトに保存すると, models/ の下に候補を並べ, config と既定の定義は変えない', async ({
  page,
}) => {
  const config = `${project}/configs/default/train.yaml`
  const configBefore = readFileSync(config, 'utf-8')
  const modelBefore = readFileSync(modelFile, 'utf-8')
  await openEditor(page)
  const dialog = await openDialog(page)
  const save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await save.getByLabel('学習のプロジェクトか問題').fill(project)
  await save.getByLabel('models/ の下の名前').fill('e2e_candidate')
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  const target = save.getByRole('group', { name: '保存先' })
  await expect(target).toContainText(`${project}/models/e2e_candidate.yaml`)
  await expect(target).toContainText('モデルの定義の候補')
  await expect(target).not.toContainText('既にファイルがあります')
  await target.getByRole('button', { name: 'この場所に保存' }).click()
  await expect(save.getByRole('status')).toContainText('models/e2e_candidate.yaml に保存しました')
  expect(readFileSync(`${project}/models/e2e_candidate.yaml`, 'utf-8')).toContain('nodes')
  expect(readFileSync(modelFile, 'utf-8')).toBe(modelBefore)
  expect(readFileSync(config, 'utf-8')).toBe(configBefore)

  // 確かめた後に名前を書き換えると, 確かめ直すように出す
  await save.getByLabel('models/ の下の名前').fill('-bad')
  await expect(save).toContainText('保存先を確認し直してください')

  // 確認に失敗するとエラーだけを出し, 前の保存先と保存の通知を消す
  // (先頭の - は使えない)
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  await expect(save.getByRole('alert')).toContainText('先頭に - は使えません')
  await expect(save).not.toContainText('保存先を確認し直してください')
  await expect(save.getByRole('group', { name: '保存先' })).toHaveCount(0)
  await expect(save.getByRole('status')).not.toContainText('に保存しました')

  // 失敗した後に書き換えても, 再確認の通知は出さない (エラーのまま)
  await save.getByLabel('models/ の下の名前').fill('model')
  await expect(save.getByRole('alert')).toBeVisible()
  await expect(save).not.toContainText('保存先を確認し直してください')

  // 既定の保存先と同じ名前は, 既定の定義を上書きすると添える
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  await expect(save.getByRole('group', { name: '保存先' })).toContainText(
    '既定の定義を上書きします',
  )

  // 名前を消すと, 既定の保存先に戻る
  await save.getByLabel('models/ の下の名前').fill('')
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  await expect(save.getByRole('group', { name: '保存先' })).toContainText('models/model.yaml')

  // 規則に合わない名前は, 理由を出して確かめない
  await save.getByLabel('models/ の下の名前').fill('../outside')
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  await expect(save.getByRole('alert')).toContainText('使えません')

  // 保存先を決められない場所 (学習のプロジェクトでないディレクトリ) も,
  // エラーだけを出す
  await save.getByLabel('models/ の下の名前').fill('')
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  await expect(save.getByRole('group', { name: '保存先' })).toBeVisible()
  await save.getByLabel('学習のプロジェクトか問題').fill(dataset)
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  await expect(save.getByRole('alert')).toContainText('学習のプロジェクト')
  await expect(save).not.toContainText('保存先を確認し直してください')
  await expect(save.getByRole('group', { name: '保存先' })).toHaveCount(0)
})

test('models/ の下の名前を付けて保存した定義は, ダイアログを開き直すと同じ名前が入り, そのまま保存し直せる', async ({
  page,
}) => {
  page.on('dialog', (dialog) => void dialog.accept())
  const file = `${project}/models/e2e_remembered.yaml`
  await openEditor(page)
  let dialog = await openDialog(page)
  let save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  const name = () => save.getByLabel('models/ の下の名前')
  await save.getByLabel('学習のプロジェクトか問題').fill(project)
  await name().fill('e2e_remembered')
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  await expectSaved(page, dialog, file)
  await dialog.getByRole('button', { name: '閉じる' }).click()

  // 保存する名前が別の定義 (別の候補) では, 前の名前を入れない
  await page.getByLabel('保存する名前').fill('e2e_other')
  await page.getByLabel('保存する名前').press('Tab')
  dialog = await openDialog(page)
  save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await expect(name()).toHaveValue('')
  await dialog.getByRole('button', { name: '閉じる' }).click()

  // 同じ定義 (保存する名前が model) は, 読み込み直した後も同じ名前が入り, 打ち直さずに
  // 保存し直せる (既にあるファイルは上書きを確かめる)
  await reloadEditor(page)
  await expect(page.getByLabel('保存する名前')).toHaveValue('model')
  dialog = await openDialog(page)
  save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await expect(name()).toHaveValue('e2e_remembered')
  await save.getByLabel('学習のプロジェクトか問題').fill(project)
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  await expect(save.getByRole('group', { name: '保存先' })).toContainText(
    `${project}/models/e2e_remembered.yaml`,
  )
  await expectSaved(page, dialog, file, true)
})

test('記録の無いプロジェクトでも, 保存先を確かめると config のデータセットの場所が入る', async ({
  page,
}) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await save.getByLabel('学習のプロジェクトか問題').fill(project)
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  await expect(save.getByRole('group', { name: '保存先' })).toContainText('models/model.yaml')

  // 打つ前のデータセットの欄に, config の data.dataset (プロジェクトから) が入る
  const field = dialog
    .getByRole('region', { name: 'データセットから入力と出力を作る' })
    .getByLabel('データセットのフォルダ')
  await expect(field).toHaveValue(`${project}/outputs/dataset`)
})

test('問題の設定を一覧から選ぶと, 記録のデータセットと保存先が入り, そのまま保存できる', async ({
  page,
}) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const list = dialog.getByRole('list', { name: '問題の設定の段階で保存した問題' })

  // プロジェクトを書き出していない問題の設定は, 理由を付けて選べない
  const draft = list.getByRole('button', { name: /e2e の下書き/ })
  await expect(draft).toBeDisabled()
  await expect(draft).toContainText('学習のプロジェクトを書き出していません')

  // 書き出してあり, 定義の保存場所の記録だけが無いものは, その理由で選べない
  const noSpec = list.getByRole('button', { name: /e2e の定義の記録なし/ })
  await expect(noSpec).toBeDisabled()
  await expect(noSpec).toContainText('書き出してありますが')

  // 打った後のデータセットの欄も, 選んだ記録の場所に変わる
  const data = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  const field = data.getByLabel('データセットのフォルダ')
  await field.fill('/somewhere/else')
  const recorded = list.getByRole('button', { name: /e2e の売上/ })
  await recorded.click()
  await expect(recorded).toHaveAttribute('aria-pressed', 'true')

  // 保存先は記録の場所 (場所を打たずに決まる)
  const save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await expect(save.getByLabel('学習のプロジェクトか問題')).toHaveValue(
    /problems\/recorded\/problem\.yaml$/,
  )
  const target = save.getByRole('group', { name: '保存先' })
  await expect(target).toContainText(modelFile)
  await expect(target).toContainText('問題 e2e の売上 の記録の保存先')
  await expect(field).toHaveValue(dataset)

  // そのまま入力と出力を作り, 保存できる (既にあれば上書きを確かめる)
  await data.getByRole('button', { name: '入力と出力を作る' }).click()
  await expect(data.getByRole('status')).toContainText('出力の値の数 3')
  page.on('dialog', (confirm) => void confirm.accept())
  await target.getByRole('button', { name: 'この場所に保存' }).click()
  await expect(save.getByRole('status')).toContainText('models/model.yaml に保存しました')
  await expect(save.getByRole('status')).toHaveAttribute('title', modelFile)
  expect(readFileSync(modelFile, 'utf-8')).toContain('out_features: 3')

  // 書いた定義と同じものは下書きに残さない
  // (下書きを書くまで待ってから読み込み直しても, 戻すかを聞かない)
  await dialog.getByRole('button', { name: '閉じる' }).click()
  // 学習のプロジェクトに書いた定義なので, 保存の目印 (*) は出さず, 保存済みと出す
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()
  await expect(page.getByText('学習のプロジェクトに保存済み')).toBeVisible()
  await page.waitForTimeout(1500)
  await reloadEditor(page)
  await expect(page.locator('.react-flow')).toBeVisible()
  await expect(page.getByRole('region', { name: '保存していない定義の下書き' })).toHaveCount(0)
})

test('テンプレートのある問題の設定を新しく始めるときに選ぶとテンプレートを開き, 定義があるときは選べるようにする', async ({
  page,
}) => {
  await openEditor(page)
  let dialog = await openDialog(page)
  let rank = dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e の推薦/ })
  await expect(rank).toContainText('テンプレート: two_tower_retrieval')

  // 新規の画面で選ぶと, テンプレートを開いたまま続けられる (保存先は今までどおり記録の場所)
  await rank.click()
  let note = dialog.getByRole('region', { name: '役割に合うテンプレート' })
  await expect(note.getByRole('status')).toContainText(
    '問題 e2e の推薦 の役割に合うテンプレート two_tower_retrieval を開きました',
  )
  await expect(note.getByRole('button')).toHaveCount(0)
  const save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await expect(save.getByRole('group', { name: '保存先' })).toContainText(
    `${rankProject}/models/model.yaml`,
  )
  await dialog.getByRole('button', { name: '閉じる' }).click()
  await expect(page.locator('[data-id="user_fc1"]')).toBeVisible({ timeout: 20_000 })
  // まだどこにも保存していないので, 保存していない変更になる (通知はダイアログの中だけ)
  await expect(page.getByRole('button', { name: '保存 *' })).toBeVisible()
  await expect(page.getByText('テンプレート two_tower_retrieval を開きました')).toHaveCount(0)

  // 既に定義がある場合は上書きせず, 「テンプレートを開く」で選ぶ
  await openEditor(page)
  await page.getByRole('button', { name: '開く', exact: true }).click()
  await page.getByRole('button', { name: 'mlp', exact: true }).click()
  await expect(page.locator('[data-id="fc1"]')).toBeVisible({ timeout: 20_000 })
  dialog = await openDialog(page)
  rank = dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e の推薦/ })
  await rank.click()
  note = dialog.getByRole('region', { name: '役割に合うテンプレート' })
  await expect(note.getByRole('status')).toContainText('今の定義があるので開いていません')
  await expect(page.locator('[data-id="fc1"]')).toHaveCount(1)
  // 保存していない変更が無くても, 今の定義を置き換えるので確かめる
  let asked = ''
  page.once('dialog', (confirm) => {
    asked = confirm.message()
    void confirm.accept()
  })
  await note.getByRole('button', { name: 'テンプレート two_tower_retrieval を開く' }).click()
  await expect(note.getByRole('status')).toContainText('を開きました')
  expect(asked).toContain('今の定義をテンプレートで置き換えますか')
  await dialog.getByRole('button', { name: '閉じる' }).click()
  await expect(page.locator('[data-id="user_fc1"]')).toBeVisible({ timeout: 20_000 })
  await expect(page.locator('[data-id="fc1"]')).toHaveCount(0)

  // 開いたテンプレートは保存していないので, 閉じるときに確かめる
  const unload = new Promise<string>((resolve) =>
    page.once('dialog', (confirm) => {
      resolve(confirm.type())
      void confirm.accept()
    }),
  )
  await page.close({ runBeforeUnload: true })
  expect(await unload).toBe('beforeunload')
})

test('前の問題で選んだモデルの定義を開き, 中が合わなければ保存を止めて, 直すかテンプレートから始めるかを選べる', async ({
  page,
}) => {
  // ML-Studio の代わりに, 次の問題の始まりの定義を頼む
  const asked = await page.request.post('/api/problems/carry', {
    data: {
      path: `${problems}/c1c1c1c1c1c1/problem.yaml`,
      previous: `${problems}/c0c0c0c0c0c0/problem.yaml`,
      run: 'e2e_run/2026-11-20/10-00-00',
    },
  })
  expect(asked.ok()).toBe(true)
  await openEditor(page)
  let dialog = await openDialog(page)
  await dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e の次の月の解約/ })
    .click()
  const carried = dialog.getByRole('region', { name: '前の問題で選んだモデル' })
  await expect(carried.getByRole('status')).toContainText(
    '前の問題「e2e の前の月の解約」で選んだモデルの定義を開きました',
  )
  const template = dialog.getByRole('region', { name: '役割に合うテンプレート' })
  await expect(template.getByRole('status')).toContainText(
    '前の問題で選んだモデルの定義を開いたので開いていません',
  )

  // 列が 1 つ増えたので, 入力の直後の正規化が合わない. 保存は止め, 直す部品を開ける
  await dialog.getByRole('button', { name: '入力と出力を作る' }).click()
  const misfit = dialog.getByRole('region', { name: 'モデルの中で合わない所' })
  await expect(misfit.getByRole('listitem')).toContainText('norm: ', { timeout: 20_000 })
  const save = dialog.getByRole('button', { name: 'この場所に保存' })
  await expect(save).toBeDisabled()
  await misfit.getByRole('button', { name: '「調整する」で直す' }).click()
  await expect(dialog).toHaveCount(0)
  await expect(page.getByRole('complementary', { name: '詳細' })).toContainText('nn.LayerNorm')

  // テンプレートから始めれば, 入力と出力を作って保存できる
  dialog = await openDialog(page)
  await dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e の次の月の解約/ })
    .click()
  page.once('dialog', (confirm) => void confirm.accept())
  await misfit.getByRole('button', { name: 'テンプレート mlp から始める' }).click()
  await expect(template.getByRole('status')).toContainText('テンプレート mlp を開きました')
  await dialog.getByRole('button', { name: '入力と出力を作る' }).click()
  await expect(misfit).toHaveCount(0)
  await expectSaved(page, dialog, `${carriedProject}/models/model.yaml`)
})

/**
 * 次の 1 回の要求の応答を止めておき, 返した関数を呼ぶと通す (2 回目からは止めない).
 * page.route の times は使わない (times の回数を使い切ると Playwright が割り込みをやめ, 止めている要求も
 * そのまま通るため)
 */
async function holdNext(page: Page, url: string) {
  let release = () => {}
  let used = false
  const held = new Promise<void>((resolve) => (release = resolve))
  await page.route(url, async (route) => {
    if (used) return route.continue()
    used = true
    const response = await route.fetch()
    await held
    await route.fulfill({ response })
  })
  return release
}

test('保存先の確認とテンプレートの読み込みの間は「入力と出力を作る」を押せず, 開いたテンプレートに作った入力と出力が残る', async ({
  page,
}) => {
  await openEditor(page)
  const releaseTarget = await holdNext(page, '**/api/project/target')
  const releaseTemplate = await holdNext(page, '**/api/examples/tabular_autoencoder')
  const dialog = await openDialog(page)
  const data = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  const make = data.getByRole('button', { name: '入力と出力を作る' })
  // 場所を打ってあっても, 終わるまで押せない
  await data.getByLabel('データセットのフォルダ').fill(`${anomalyProject}/outputs/dataset`)
  await expect(make).toBeEnabled()
  await dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e の異常の検知/ })
    .click()
  await expect(make).toBeDisabled()
  await expect(make).toHaveAccessibleDescription(
    '保存先を確認しています。終わると「入力と出力を作る」を押せます。',
  )
  releaseTarget()
  await expect(make).toHaveAccessibleDescription(
    'テンプレートを開いています。終わると「入力と出力を作る」を押せます。',
  )
  await expect(make).toBeDisabled()
  releaseTemplate()
  const note = dialog.getByRole('region', { name: '役割に合うテンプレート' })
  await expect(note.getByRole('status')).toContainText(
    'テンプレート tabular_autoencoder を開きました',
  )

  // 開き終わると押せて, テンプレートの定義に入力と出力が入ったまま残る
  await make.click()
  await expect(data.getByRole('status')).toContainText(
    '定義がテンプレート tabular_autoencoder のままなので、データに合わせる引数をテンプレートの書き換え',
  )
  await dialog.getByRole('button', { name: '閉じる' }).click()
  await expect(page.locator('[data-id="dec2"]')).toContainText('[4, 3]', { timeout: 20_000 })
})

test('テンプレートの読み込みの間に入力と出力が入ったら, テンプレートは開かず, 作った定義を残す', async ({
  page,
}) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const data = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  // データセットを読んでいる間に, 一覧からテンプレートのある問題を選ぶ
  const releaseInputs = await holdNext(page, '**/api/dataset/inputs')
  const releaseTemplate = await holdNext(page, '**/api/examples/tabular_autoencoder')
  await data.getByLabel('データセットのフォルダ').fill(dataset)
  await data.getByRole('button', { name: '入力と出力を作る' }).click()
  await expect(data.getByRole('button', { name: '読んでいます…' })).toBeDisabled()
  await dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e の異常の検知/ })
    .click()
  await expect(data).toContainText('テンプレートを開いています。')
  releaseInputs()
  await expect(data.getByRole('status')).toContainText('入力 x [4, 3]')
  releaseTemplate()

  // テンプレートで置き換えず, 開かなかった理由と「テンプレートを開く」を出す
  const note = dialog.getByRole('region', { name: '役割に合うテンプレート' })
  await expect(
    note.getByRole('button', { name: 'テンプレート tabular_autoencoder を開く' }),
  ).toBeEnabled()
  await expect(note.getByRole('status')).toContainText('保存していない変更があるので開いていません')
  await dialog.getByRole('button', { name: '閉じる' }).click()
  await expect(page.locator('[data-id="head"]')).toContainText('[4, 3]', { timeout: 20_000 })
  await expect(page.locator('[data-id="dec2"]')).toHaveCount(0)
})

test('異常の検知の問題の設定を新しく始めるときに選ぶと自己符号化器のテンプレートを開き, 入力と出力の幅を学習に使う列の数にする', async ({
  page,
}) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const problems = dialog.getByRole('list', { name: '問題の設定の段階で保存した問題' })
  const anomaly = problems.getByRole('button', { name: /e2e の異常の検知/ })
  await expect(anomaly).toContainText('テンプレート: tabular_autoencoder')

  // 距離に基づく度合いはテンプレートの名前を出さず, 定義が要らない理由で選べない
  const distance = problems.getByRole('listitem').filter({ hasText: 'e2e の距離の度合い' })
  await expect(distance).toContainText('モデルの定義は必要ありません')
  await expect(distance).not.toContainText('テンプレート:')

  // 新規の画面で選ぶとテンプレートを開き, 保存先は記録の場所
  await anomaly.click()
  const note = dialog.getByRole('region', { name: '役割に合うテンプレート' })
  await expect(note.getByRole('status')).toContainText(
    '問題 e2e の異常の検知 の役割に合うテンプレート tabular_autoencoder を開きました',
  )
  await expect(note.getByRole('button')).toHaveCount(0)
  await expect(
    dialog
      .getByRole('region', { name: '学習のプロジェクトに保存' })
      .getByRole('group', { name: '保存先' }),
  ).toContainText(`${anomalyProject}/models/model.yaml`)

  // テンプレートのままの幅 16 は, 記録のデータセットの学習に使う列の数 3 と違うので, 保存させない
  const anomalyFile = `${anomalyProject}/models/model.yaml`
  await expectBlocked(dialog, anomalyFile)

  // 記録のデータセットから入力と出力を作ると, 幅を学習に使う 3 列にする (正解の列は数えない)
  const data = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await expect(data.getByLabel('データセットのフォルダ')).toHaveValue(
    `${anomalyProject}/outputs/dataset`,
  )
  await data.getByRole('button', { name: '入力と出力を作る' }).click()
  const result = data.getByRole('status')
  await expect(result).toContainText(
    'データセットから入れました: 入力 x [4, 3]、タスク 異常の検知、目的変数 is_anomaly、出力の値の数 3',
  )
  await expect(result).toContainText(
    '問題 e2e の異常の検知 は異常の検知 (オートエンコーダー)なので、入力と出力の幅を、学習に使う列の数 3 にしました ' +
      '(オートエンコーダーは入力を作り直すので、出力を入力と同じ幅にします。正解ラベルの列 is_anomaly は数えません)',
  )
  await expect(result).toContainText(
    '定義がテンプレート tabular_autoencoder のままなので、データに合わせる引数をテンプレートの書き換え',
  )
  await expect(result).toContainText(
    'テンプレートの引数 features (学習に使う列の数) を 16 から 3 にしました (入力 x の形の 2 番目、enc1 の in_features、dec2 の out_features)',
  )

  // 作った定義は骨組みに合うので, 合わない所を出さずに書く
  await expectSaved(page, dialog, anomalyFile)
  expect(readFileSync(anomalyFile, 'utf-8')).toContain('in_features: 3')
  await dialog.getByRole('button', { name: '閉じる' }).click()

  // 縮めた幅は変えず, 再構成は入力と同じ形 (エラー 0 件は確認の結果が届く前にも出るので,
  // 入れた後の形を先に待つ)
  await expect(page.locator('[data-id="dec2"]')).toContainText('[4, 3]', { timeout: 20_000 })
  await expect(page.locator('[data-id="enc2"]')).toContainText('[4, 4]')
  await expect(decide(page)).toContainText('エラー 0 件')
  // 学習のプロジェクトに書いた定義なので, 保存の目印 (*) は出さず, 保存済みと出す
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()
  await expect(page.getByText('学習のプロジェクトに保存済み')).toBeVisible()
})

test('効果の見積もりの問題の設定を新しく始めるときに選ぶと効果のテンプレートを開き, 入力の幅を処置の列を除いた列の数にする', async ({
  page,
}) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const uplift = dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e のクーポンの効果/ })
  await expect(uplift).toContainText('テンプレート: tabular_uplift')

  // 新規の画面で選ぶとテンプレートを開き, 保存先は記録の場所
  await uplift.click()
  const note = dialog.getByRole('region', { name: '役割に合うテンプレート' })
  await expect(note.getByRole('status')).toContainText(
    '問題 e2e のクーポンの効果 の役割に合うテンプレート tabular_uplift を開きました',
  )
  await expect(note.getByRole('button')).toHaveCount(0)
  await expect(
    dialog
      .getByRole('region', { name: '学習のプロジェクトに保存' })
      .getByRole('group', { name: '保存先' }),
  ).toContainText(`${upliftProject}/models/model.yaml`)

  // テンプレートのままの幅は骨組みが読む数と違うので, 保存させない
  const file = `${upliftProject}/models/model.yaml`
  await expectBlocked(dialog, file)

  // 記録のデータセットから入力と出力を作ると, 入力の幅を 2 列にし (処置の列, 結果の列,
  // 行の id の列は数えない), 2 つの出力はどちらも 1
  const data = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await expect(data.getByLabel('データセットのフォルダ')).toHaveValue(
    `${upliftProject}/outputs/dataset`,
  )
  await data.getByRole('button', { name: '入力と出力を作る' }).click()
  const result = data.getByRole('status')
  await expect(result).toContainText(
    'データセットから入れました: 入力 x [4, 2]、タスク 効果を見積もる (uplift)、目的変数 purchased、出力の値の数 1',
  )
  await expect(result).toContainText(
    '問題 e2e のクーポンの効果 は効果の見積もりなので、入力の幅を、学習に使う列の数 2 にしました。' +
      '入力に入れない列: 処置 (行動したかどうか。クーポンを配ったかなど) の列 coupon、' +
      '結果 (行動の後にどうなったか。買ったかなど) の列 purchased、行を見分ける id の列 customer_id。' +
      '効果は処置したときとしないときの結果の差として学ぶので、処置と結果は入力に入れません。' +
      '効果の見積もりの 2 つの出力 (処置したときと、しないときの結果の予測) は、' +
      'どちらも 1 行に 1 つの値です',
  )
  await expect(result).toContainText(
    '定義がテンプレート tabular_uplift のままなので、データに合わせる引数をテンプレートの書き換え',
  )
  await expect(result).toContainText(
    'テンプレートの引数 features (学習に使う列の数) を 16 から 2 にしました (入力 x の形の 2 番目、treated1 の in_features、control1 の in_features)',
  )
  await expect(result).toContainText(
    '出力 treated と control の値の数はテンプレートの 1 のままです',
  )

  // 作った定義は骨組みに合うので, 合わない所を出さずに書く
  await expectSaved(page, dialog, file)
  await dialog.getByRole('button', { name: '閉じる' }).click()

  // 隠れ層の幅は変えず, 2 つの出力はどちらも (バッチ, 1) (エラー 0 件は確認の結果が届く前にも
  // 出るので, 入れた後の形を先に待つ)
  await expect(page.locator('[data-id="treated1"]')).toContainText('[4, 32]', {
    timeout: 20_000,
  })
  await expect(page.locator('[data-id="treated2"]')).toContainText('[4, 1]')
  await expect(page.locator('[data-id="control2"]')).toContainText('[4, 1]')
  await expect(decide(page)).toContainText('エラー 0 件')
  // 学習のプロジェクトに書いた定義なので, 保存の目印 (*) は出さず, 保存済みと出す
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()
  await expect(page.getByText('学習のプロジェクトに保存済み')).toBeVisible()
})

test('価格の最適化の問題の設定を新しく始めるときに選ぶと売れ行きのテンプレートを開き, 入力の幅を特徴の列と値段の列の数にする', async ({
  page,
}) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const price = dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e の値段の見直し/ })
  await expect(price).toContainText('テンプレート: tabular_price')

  // 新規の画面で選ぶとテンプレートを開き, 保存先は記録の場所
  await price.click()
  const note = dialog.getByRole('region', { name: '役割に合うテンプレート' })
  await expect(note.getByRole('status')).toContainText(
    '問題 e2e の値段の見直し の役割に合うテンプレート tabular_price を開きました',
  )
  await expect(note.getByRole('button')).toHaveCount(0)
  await expect(
    dialog
      .getByRole('region', { name: '学習のプロジェクトに保存' })
      .getByRole('group', { name: '保存先' }),
  ).toContainText(`${priceProject}/models/model.yaml`)

  // テンプレートのままの幅は骨組みが読む数と違うので, 保存させない
  const file = `${priceProject}/models/model.yaml`
  await expectBlocked(dialog, file)

  // 記録のデータセットから入力と出力を作ると, 入力の幅を特徴の 2 列と値段の 1 列の 3 にし
  // (売れた数, 原価, 商品の id, 行の id の列は数えない), 出力 units の値の数 1 はそのまま
  const data = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await expect(data.getByLabel('データセットのフォルダ')).toHaveValue(
    `${priceProject}/outputs/dataset`,
  )
  await data.getByRole('button', { name: '入力と出力を作る' }).click()
  const result = data.getByRole('status')
  await expect(result).toContainText(
    'データセットから入れました: 入力 x [4, 3]、タスク 価格の最適化、目的変数 units、出力の値の数 1',
  )
  await expect(result).toContainText(
    '問題 e2e の値段の見直し は価格の最適化なので、' +
      '入力の幅を、商品の特徴の列と値段の列を合わせた 3 列にしました。' +
      '値段 (商品の売り値) の列 price は入力の最後の列です。' +
      '次の列は入力に入れません: 販売数 (予測する値) の列 units、' +
      '原価 (仕入れか作るのにかかる値段。利益の計算に使う) の列 unit_cost、' +
      '商品の id (値段を選ぶ単位) の列 product_id、行を見分ける id の列 record_id',
  )
  await expect(result).toContainText(
    '定義がテンプレート tabular_price のままなので、データに合わせる引数をテンプレートの書き換え',
  )
  await expect(result).toContainText(
    'テンプレートの引数 features (学習に使う列の数) を 17 から 3 にしました (入力 x の形の 2 番目、units1 の in_features)',
  )
  await expect(result).toContainText(
    '出力の値の数は変えていません (販売数の予測は 1 行に 1 つの値なので、テンプレートの 1 のまま使います)',
  )

  // 作った定義は骨組みに合うので, 合わない所を出さずに書く
  await expectSaved(page, dialog, file)
  await dialog.getByRole('button', { name: '閉じる' }).click()

  // 隠れ層の幅は変えず, 出力は (バッチ, 1) (エラー 0 件は確認の結果が届く前にも出るので, 入れた
  // 後の形を先に待つ)
  await expect(page.locator('[data-id="units1"]')).toContainText('[4, 32]', {
    timeout: 20_000,
  })
  await expect(page.locator('[data-id="units_softplus"]')).toContainText('[4, 1]')
  await expect(decide(page)).toContainText('エラー 0 件')
  // 学習のプロジェクトに書いた定義なので, 保存の目印 (*) は出さず, 保存済みと出す
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()
  await expect(page.getByText('学習のプロジェクトに保存済み')).toBeVisible()
})

test('需要の予測と発注の問題の設定を新しく始めるときに選ぶと需要のテンプレートを開き, 入力の幅と出力の値の数を学ぶ水準の数にする', async ({
  page,
}) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const demand = dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e の発注の見直し/ })
  await expect(demand).toContainText('テンプレート: tabular_demand')

  // 新規の画面で選ぶとテンプレートを開き, 保存先は記録の場所
  await demand.click()
  const note = dialog.getByRole('region', { name: '役割に合うテンプレート' })
  await expect(note.getByRole('status')).toContainText(
    '問題 e2e の発注の見直し の役割に合うテンプレート tabular_demand を開きました',
  )
  await expect(note.getByRole('button')).toHaveCount(0)
  await expect(
    dialog
      .getByRole('region', { name: '学習のプロジェクトに保存' })
      .getByRole('group', { name: '保存先' }),
  ).toContainText(`${demandProject}/models/model.yaml`)

  // テンプレートのままの幅と水準の数は骨組みが読む数と違うので, 保存させない
  const file = `${demandProject}/models/model.yaml`
  await expectBlocked(dialog, file)

  // 記録のデータセットから入力と出力を作ると, 入力の幅を学習に使う 5 列にし, 出力 quantiles
  // の値の数を学習の設定の学ぶ水準 (答えた 0.1 と 0.9 に, 0.5 と水準 τ 0.75 を足したもの) の数 4 にする
  const data = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await expect(data.getByLabel('データセットのフォルダ')).toHaveValue(
    `${demandProject}/outputs/dataset`,
  )
  await data.getByRole('button', { name: '入力と出力を作る' }).click()
  const result = data.getByRole('status')
  await expect(result).toContainText(
    'データセットから入れました: 入力 x [4, 5]、タスク 需要の予測と発注、目的変数 demand、出力の値の数 4',
  )
  await expect(result).toContainText(
    '問題 e2e の発注の見直し は需要の予測と発注なので、' +
      '入力の幅を、学習に使う 5 列にしました ' +
      '(商品の特徴、過去の販売数のラグと移動平均、曜日などの列)。' +
      '次の列は入力に入れません: ' +
      '日ごとの販売数 (予測期間の合計が予測する値) の列 units、' +
      '商品の id (発注の数を決める単位) の列 product_id、日付 (発注を決める日) の列 date、' +
      '在庫の数 (発注の数から引く) の列 stock、行を見分ける id の列 record_id',
  )
  await expect(result).toContainText(
    '定義がテンプレート tabular_demand のままなので、データに合わせる引数をテンプレートの書き換え',
  )
  await expect(result).toContainText(
    'テンプレートの引数 features (学習に使う列の数) を 16 から 5 にしました (入力 x の形の 2 番目、demand1 の in_features)',
  )
  await expect(result).toContainText(
    '出力 quantiles の値の数を、学ぶ分位点の水準 (0.1, 0.5, 0.75, 0.9) の数 4 ' +
      '(学習のプロジェクトの設定にある水準。水準ごとに 1 つの値) にしました ' +
      '(テンプレートの引数 levels を 9 から 4 に: demand2 の out_features)',
  )

  // 作った定義は骨組みに合うので, 合わない所を出さずに書く
  await expectSaved(page, dialog, file)
  await dialog.getByRole('button', { name: '閉じる' }).click()

  // 隠れ層の幅は変えず, 出力は (バッチ, 水準の数) (エラー 0 件は確認の結果が届く前にも出るので,
  // 入れた後の形を先に待つ)
  await expect(page.locator('[data-id="demand1"]')).toContainText('[4, 32]', {
    timeout: 20_000,
  })
  await expect(page.locator('[data-id="demand_cumsum"]')).toContainText('[4, 4]')
  await expect(decide(page)).toContainText('エラー 0 件')
  // 学習のプロジェクトに書いた定義なので, 保存の目印 (*) は出さず, 保存済みと出す
  await expect(page.getByRole('button', { name: '保存', exact: true })).toBeVisible()
  await expect(page.getByText('学習のプロジェクトに保存済み')).toBeVisible()
})

test('ランキングの問題の設定を選んで入力と出力を作ると, 入力の大きさを学習用のユーザーと品物の数にし, 決め方を出す', async ({
  page,
}) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  await dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e の推薦/ })
    .click()
  await expect(
    dialog.getByRole('region', { name: '役割に合うテンプレート' }).getByRole('status'),
  ).toContainText('テンプレート two_tower_retrieval を開きました')

  // テンプレートのままのユーザーと品物の数は骨組みが読む数と違うので, 保存させない
  const file = `${rankProject}/models/model.yaml`
  await expectBlocked(dialog, file)

  // 欄には記録の反応の表のファイルが入り, 問題の設定も渡す
  const data = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await expect(data.getByLabel('データセットのフォルダ')).toHaveValue(
    /rank_project\/outputs\/interactions\.csv$/,
  )
  await expect(data).toContainText('ランキング: 入力 user と item の大きさを')
  await data.getByRole('button', { name: '入力と出力を作る' }).click()

  // 反応の表の 7 人と 5 品のうち, 学習用にいる 6 人と 4 品にする (決め方を初めに出す)
  const result = data.getByRole('status')
  await expect(result).toContainText('反応の表から入れました: 入力 user [4, 6]、item [4, 4]')
  await expect(result).toContainText(
    '問題 e2e の推薦 はランキングなので、入力 user の大きさを学習用のユーザーの数 6 に、' +
      'item の大きさを学習用のアイテムの数 4 にしました',
  )
  await expect(result).toContainText(
    '(時刻の順に分けた学習用の反応は 32 行。分ける割合は学習のプロジェクトの設定にある、検証用 0.1 とテスト用 0.1',
  )
  await expect(result).toContainText(
    '定義がテンプレート two_tower_retrieval のままなので、データに合わせる引数をテンプレートの書き換え',
  )
  await expect(result).toContainText(
    'テンプレートの引数 users (学習用のユーザーの数) を 12 から 6 にしました (入力 user の形の 2 番目、user_fc1 の in_features)',
  )
  await expect(result).toContainText(
    'テンプレートの引数 items (学習用のアイテムの数) を 20 から 4 にしました (入力 item の形の 2 番目、item_fc1 の in_features)',
  )

  // 作った定義は骨組みに合うので, 合わない所を出さずに書く
  await expectSaved(page, dialog, file)
  await dialog.getByRole('button', { name: '閉じる' }).click()
  await expect(page.locator('[data-id="user_fc1"]')).toBeVisible({ timeout: 20_000 })
  await expect(decide(page)).toContainText('エラー 0 件', { timeout: 20_000 })
})

test('名前を書いてから問題の設定を一覧から選ぶと, 記録のプロジェクトの models/ の下の名前が保存先になる', async ({
  page,
}) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await save.getByLabel('models/ の下の名前').fill('e2e_picked')
  await dialog
    .getByRole('list', { name: '問題の設定の段階で保存した問題' })
    .getByRole('button', { name: /e2e の売上/ })
    .click()
  const target = save.getByRole('group', { name: '保存先' })
  await expect(target).toContainText(`${project}/models/e2e_picked.yaml`)
  await expect(target).toContainText('モデルの定義の候補')
})

test('確認が重なった場合は最後の確認の結果だけを出し, 確認に失敗すると一覧の選択を外す', async ({
  page,
}) => {
  await openEditor(page)
  const dialog = await openDialog(page)
  const list = dialog.getByRole('list', { name: '問題の設定の段階で保存した問題' })
  const recorded = list.getByRole('button', { name: /e2e の売上/ })
  const save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  const field = save.getByLabel('学習のプロジェクトか問題')
  const button = save.getByRole('button', { name: /保存先を確認する|確認しています/ })
  const target = save.getByRole('group', { name: '保存先' })

  // 次の 1 回の確認を遅らせる (late が成功かエラーで返す). 返し終わるまで待つ
  // ための Promise を包んで返す (async の関数から Promise をそのまま返すと,
  // 呼ぶ側の await が返し終わるまで待つため)
  const delayNext = async (late: 'success' | 'error') => {
    let finish = () => {}
    const finished = new Promise<void>((resolve) => (finish = resolve))
    await page.route(
      '**/api/project/target',
      async (route) => {
        const response = late === 'success' ? await route.fetch() : null
        await new Promise((resolve) => setTimeout(resolve, 1500))
        await (response
          ? route.fulfill({ response })
          : route.fulfill({ status: 422, json: { detail: '遅れて返ったエラー' } }))
        finish()
      },
      { times: 1 },
    )
    return { finished }
  }

  // 打った場所の確認が遅れて成功で返っても, 後に一覧から選んだ確認の
  // 結果のまま (再確認の通知を出さず, 一覧の選択も外さない)
  let delayed = await delayNext('success')
  await field.fill(project)
  await button.click()
  await expect(button).toHaveText('確認しています…')
  await recorded.click()
  await delayed.finished
  await page.waitForTimeout(300)
  await expect(field).toHaveValue(/problems\/recorded\/problem\.yaml$/)
  await expect(target).toContainText('問題 e2e の売上 の記録の保存先')
  await expect(save).not.toContainText('保存先を確認し直してください')
  await expect(recorded).toHaveAttribute('aria-pressed', 'true')

  // 遅れてエラーで返っても, 後の確認の結果のまま
  delayed = await delayNext('error')
  await field.fill(project)
  await button.click()
  await expect(button).toHaveText('確認しています…')
  await recorded.click()
  await delayed.finished
  await page.waitForTimeout(300)
  await expect(save.getByRole('alert')).toHaveCount(0)
  await expect(target).toContainText('問題 e2e の売上 の記録の保存先')
  await expect(recorded).toHaveAttribute('aria-pressed', 'true')

  // 確認に失敗すると, 一覧の選択も外す (先頭の - は使えない)
  await save.getByLabel('models/ の下の名前').fill('-bad')
  await button.click()
  await expect(save.getByRole('alert')).toContainText('先頭に - は使えません')
  await expect(target).toHaveCount(0)
  await expect(recorded).toHaveAttribute('aria-pressed', 'false')
})

test('実験の定義のコピーを開き, 名前を付けてプロジェクトの models/ に保存する', async ({
  page,
}) => {
  await openEditor(page)
  await page.getByRole('button', { name: '開く', exact: true }).click()
  const open = page.getByRole('dialog', { name: '定義を開く' })
  const copies = open.getByRole('region', { name: '学習の実験の定義のコピー' })
  await copies.getByLabel('学習のプロジェクトか問題').fill(project)
  await copies.getByRole('button', { name: '実験を探す' }).click()
  const run = copies.getByRole('button', { name: /e2e_run\/2026-11-20\/10-00-00/ })
  await expect(run).toContainText('models/e2e_run.yaml')
  // 実験の状態の名前は ML-Found の表 (/api/names の states) から
  await expect(run).toContainText('models/e2e_run.yaml · 完了')
  await expect(run).toContainText('完了')
  await run.click()

  // コピーの定義が開き, 保存の仕方を知らせる
  await expect(open).toHaveCount(0)
  await expect(page.locator('[data-id="e2e_fc"]')).toContainText('[4, 2]', { timeout: 20_000 })
  await expect(page.getByText('実験の定義のコピーを開きました')).toBeVisible()

  // 今の保存の流れで, 名前を付けて models/ に書く (探したプロジェクトの場所が入る)
  const dialog = await openDialog(page)
  const save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await expect(save.getByLabel('学習のプロジェクトか問題')).toHaveValue(project)
  await save.getByLabel('models/ の下の名前').fill('e2e_from_run')
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  const target = save.getByRole('group', { name: '保存先' })
  await expect(target).toContainText(`${project}/models/e2e_from_run.yaml`)
  await target.getByRole('button', { name: 'この場所に保存' }).click()
  await expect(save.getByRole('status')).toContainText('models/e2e_from_run.yaml に保存しました')
  expect(readFileSync(`${project}/models/e2e_from_run.yaml`, 'utf-8')).toContain('e2e_fc')
})

test('幅 390 でも, ② と ③ を開かずに ① だけで入力と出力を作って学習のプロジェクトに保存できる', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/')
  // ② と ③ はたたんで始まり, ① は画面の幅に収まる
  for (const title of [/^調整する/, /^詳しく見る/]) {
    await expect(page.getByRole('button', { name: title })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
  }
  const main = decide(page).getByRole('button', { name: 'データセットと学習のプロジェクト' })
  await expect(main).toBeInViewport()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  const dialog = await openDialog(page)
  const section = dialog.getByRole('region', { name: 'データセットから入力と出力を作る' })
  await section.getByLabel('データセットのフォルダ').fill(dataset)
  await section.getByRole('button', { name: '入力と出力を作る' }).click()
  await expect(section.getByRole('status')).toContainText('入力 x [4, 3]')
  const save = dialog.getByRole('region', { name: '学習のプロジェクトに保存' })
  await save.getByLabel('学習のプロジェクトか問題').fill(project)
  await save.getByLabel('models/ の下の名前').fill('e2e_narrow')
  await save.getByRole('button', { name: '保存先を確認する' }).click()
  await save
    .getByRole('group', { name: '保存先' })
    .getByRole('button', { name: 'この場所に保存' })
    .click()
  await expect(save.getByRole('status')).toContainText('models/e2e_narrow.yaml に保存しました')
  expect(readFileSync(`${project}/models/e2e_narrow.yaml`, 'utf-8')).toContain('head')
  await dialog.getByRole('button', { name: '閉じる' }).click()
  // ① にエラーの数が出て, ② と ③ はたたんだまま
  await expect(decide(page)).toContainText('エラー 0 件', { timeout: 20_000 })
  await expect(page.getByRole('button', { name: /^調整する/ })).toHaveAttribute(
    'aria-expanded',
    'false',
  )
})
