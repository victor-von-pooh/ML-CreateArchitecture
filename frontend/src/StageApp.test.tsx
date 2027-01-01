import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type {
  DatasetInputs,
  ProblemEntry,
  ProblemList,
  ProjectNetwork,
  ProjectTarget,
  StageProgress,
} from './api/client'
import { draftKey } from './lib/draft'
import { ThemeProvider } from './lib/theme'
import { useTheme } from './lib/themeContext'
import { StageApp, type StageAppProps } from './StageApp'

/** 問題の設定の保存場所 */
const ROOT = '/home/user/.ml-pathfinder/problems'

/** 保存場所の問題の設定の 1 件 (reason があれば使えない) */
function entryOf(id: string, name: string, reason: string | null = null): ProblemEntry {
  const project = `/work/${id}`
  return {
    path: `${ROOT}/${id}/problem.yaml`,
    name,
    created_at: '2026-01-01T00:00:00',
    updated_at: '2026-01-02T00:00:00',
    usable: reason === null,
    reason,
    project: reason === null ? project : null,
    dataset: reason === null ? `${project}/outputs/dataset` : null,
    target: reason === null ? `${project}/models/model.yaml` : null,
    example: null,
    composed: false,
  }
}

const PROBLEMS: ProblemList = {
  root: ROOT,
  problems: [
    entryOf('aaaaaaaaaaaa', '総菜を作る量'),
    entryOf('bbbbbbbbbbbb', '解約の予測'),
    entryOf('cccccccccccc', '書き出していない課題', '学習のプロジェクトを書き出していません'),
  ],
  error: null,
}

/** 問題の設定の役割に合うテンプレートの定義 (入力から出力へ 1 つの部品でつなぐ) */
const TEMPLATE = {
  format_version: 1,
  name: 'tabular_mlp',
  inputs: { x: { shape: [8, 3], ui: { x: 40, y: 160 } } },
  nodes: {
    head: { unit: 'nn.Linear', args: { in_features: 3, out_features: 2 }, inputs: 'x' },
  },
  outputs: { logits: 'head' },
}

/** 確認の結果 (空の定義) */
const CHECKED = {
  issues: [],
  inferred: true,
  ok: true,
  nodes: {},
  outputs: {},
  params: 0,
  trainable: 0,
  estimated_only: false,
  yaml: '',
}

/** 式で組み立てる課題にする問題の識別子 (試しごとに空に戻す) */
let composedIds: string[] = []

/** 式で組み立てる課題にした問題か */
function composedProblem(entry: ProblemEntry): boolean {
  return composedIds.includes(entry.path.split('/').at(-2)!)
}

/** 保存先を確かめた結果 (保存場所の問題の設定か, 保存場所の外のプロジェクトのディレクトリ) */
function targetOf(text: string): ProjectTarget {
  const entry = PROBLEMS.problems.find((item) => item.path === text)
  if (entry) {
    return {
      path: entry.target!,
      source: 'problem',
      exists: false,
      project: entry.project,
      dataset: entry.dataset,
      problem: entry.name,
      problem_path: entry.path,
      example: null,
      default: false,
      composed: composedProblem(entry),
    }
  }
  return {
    path: `${text}/models/model.yaml`,
    source: 'problem',
    exists: false,
    project: text,
    dataset: `${text}/outputs/dataset`,
    problem: '写し',
    problem_path: `${text}/problem.yaml`,
    example: null,
    default: false,
    composed: false,
  }
}

/** 問題に記録した定義 (問題の識別子から. 試しごとに空に戻す) */
let recordedModels: Record<string, object> = {}

/** 式で組み立てる課題のモデルと, その定義 (試しごとに空に戻す. 初めのモデルの定義は recordedModels) */
let networkItems: ProjectNetwork[] = []
let networkModels: Record<string, object> = {}

/** 記録した定義の読みを止める門 (あれば開くまで答えない) */
let readGate: Promise<void> | null = null
/** データセットの入力の読みを止める門 (あれば開くまで答えない) */
let inputsGate: Promise<void> | null = null
/** 記録した定義の models/ の下の名前 (null なら問題の既定の保存先 model) */
let recordedName: string | null = null

/** データセットの入力の応答の本文を読み終えた目印 (試しごとに作り直す) */
let inputsRead: { promise: Promise<void>; resolve: () => void } = {
  promise: Promise.resolve(),
  resolve: () => undefined,
}

/** データセットの入力の応答を画面が受け取るまで待つ */
async function inputsReceived() {
  await inputsRead.promise
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0))
  })
}

/** API の頭 `/api/model` の下だけに答える fetch (他の場所を呼べば 404) */
function stubApi(
  base = '/api/model',
  example: string | null = null,
  progress: StageProgress | number = 404,
  dataset: DatasetInputs | number | null = null,
) {
  let resolve = () => undefined as void
  inputsRead = { promise: new Promise<void>((done) => (resolve = done)), resolve: () => resolve() }
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    if (!url.startsWith(`${base}/`)) return new Response(null, { status: 404 })
    const path = url.slice(base.length)
    if (path === '/units') return Response.json([])
    if (path === '/check') return Response.json(CHECKED)
    if (path === '/models' || path === '/examples') return Response.json([])
    if (path === '/problems') {
      const problems = PROBLEMS.problems.map((entry) => ({
        ...entry,
        composed: composedProblem(entry),
      }))
      return Response.json({ ...PROBLEMS, problems })
    }
    if (path.startsWith('/progress?')) {
      return typeof progress === 'number'
        ? new Response(JSON.stringify({ detail: '読めません' }), { status: progress })
        : Response.json(progress)
    }
    if (path === '/dataset/inputs' && method === 'POST' && dataset !== null) {
      await inputsGate
      const response =
        typeof dataset === 'number'
          ? new Response(JSON.stringify({ detail: '読めません' }), { status: dataset })
          : Response.json(dataset)
      // 本文を読み終えたら目印を立てる (画面が結果を受け取った後に不在を確かめるため)
      for (const name of ['json', 'text'] as const) {
        const read = response[name].bind(response)
        response[name] = async () => {
          const body = await read()
          inputsRead.resolve()
          return body as never
        }
      }
      return response
    }
    if (path === '/project/target' && method === 'POST') {
      const { path: text, network } = JSON.parse(String(init?.body)) as {
        path: string
        network: string | null
      }
      const target = { ...targetOf(text), example }
      if (!target.composed || networkItems.length === 0) return Response.json(target)
      const item = networkItems.find(({ name }) => name === network) ?? networkItems[0]!
      return Response.json({
        ...target,
        path: item.path,
        source: network === null ? 'problem' : 'network',
        network: item.name,
        networks: networkItems,
      })
    }
    if (example !== null && path === `/examples/${example}`) {
      return Response.json({ name: example, spec: TEMPLATE })
    }
    if (path === '/project/model/read' && method === 'POST') {
      const { path: text, network } = JSON.parse(String(init?.body)) as {
        path: string
        network: string | null
      }
      await readGate
      if (network !== null) {
        const item = networkItems.find(({ name }) => name === network)
        if (!item) return Response.json({ detail: 'モデルがありません。' }, { status: 422 })
        const spec = networkModels[network]
        return Response.json({ path: item.path, exists: spec !== undefined, spec })
      }
      const entry = PROBLEMS.problems.find((item) => item.path === text)
      const spec = entry ? recordedModels[entry.path.split('/').at(-2)!] : undefined
      const place =
        entry && recordedName !== null
          ? entry.target!.replace(/model\.yaml$/, `${recordedName}.yaml`)
          : (entry?.target ?? text)
      return Response.json({ path: place, exists: spec !== undefined, spec })
    }
    if (path === '/project/model' && method === 'PUT') {
      const { target } = JSON.parse(String(init?.body)) as { target: string }
      return Response.json({ path: target, updated_at: '2026-01-03T00:00:00', notes: [] })
    }
    return new Response(null, { status: 404 })
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

/** ブラウザに残った下書き (1 つだけあることも確かめる) */
function onlyDraft(): { spec: { inputs: object; nodes: object } } {
  const drafts = Object.values(
    JSON.parse(window.localStorage.getItem('ml-createarchitecture:drafts') ?? '{}') as Record<
      string,
      { spec: { inputs: object; nodes: object } }
    >,
  )
  expect(drafts).toHaveLength(1)
  return drafts[0]!
}

/** ML-Studio に載せたときの形 (パスの頭 `/model`, API の頭 `/api/model`) で描く */
function renderStage(props: Partial<StageAppProps> = {}) {
  const onProjectChange = vi.fn()
  const onProjectsChange = vi.fn()
  const view = render(
    <StageApp
      basename="/model"
      apiBase="/api/model"
      project={null}
      onProjectChange={onProjectChange}
      onProjectsChange={onProjectsChange}
      embedded
      {...props}
    />,
  )
  return { ...view, onProjectChange, onProjectsChange }
}

/** ② 調整する欄 (部品の一覧, キャンバス, 詳細と, 新規, 開く, 保存などの操作) を開く */
async function openAdjust() {
  fireEvent.click(await screen.findByRole('button', { name: /^調整する/ }))
}

/** 「データセットと学習のプロジェクト」のダイアログを開く */
async function openProjectDialog() {
  fireEvent.click(await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' }))
  return screen.findByRole('dialog', { name: 'データセットと学習のプロジェクト', hidden: true })
}

beforeEach(() => {
  // jsdom はダイアログを開けず, 大きさの変化も見られず, 画面を送れないので, 開いた目印,
  // 空の見張り, 何もしない送りを置く
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true
  }
  Element.prototype.scrollIntoView ??= () => undefined
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  )
  window.localStorage.clear()
  recordedModels = {}
  composedIds = []
  networkItems = []
  networkModels = {}
  readGate = null
  inputsGate = null
  recordedName = null
  document.documentElement.classList.remove('dark')
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

/** 画像の入力 x [バッチ, 1, 28, 28] のデータセットの入力 */
const IMAGE_INPUTS: DatasetInputs = {
  path: '/work/aaaaaaaaaaaa/outputs/dataset',
  inputs: [
    { name: 'x', shape: [4, 1, 28, 28], dtype: 'float32', dataset_shape: [null, 1, 28, 28] },
  ],
}

describe('データセットの入力の形の食い違い', () => {
  const MISMATCH =
    /データセットの入力の形 x \[バッチ, 1, 28, 28\] と今の定義の入力 x \[4, 16\] が違います/
  const BAND = /データセットの入力の形/

  it('記録したデータセットの入力の形が定義の入力と違えば, 作り直しを知らせる', async () => {
    stubApi('/api/model', null, 404, IMAGE_INPUTS)
    renderStage({ project: 'aaaaaaaaaaaa' })
    // このファイルで最初に動くテストなので, モジュールを読んで画面を初めて描く時間もここに
    // かかる. CI の遅い機械では既定の 1 秒を超えて落ちたことがあるので, 5 秒まで待つ
    const note = await screen.findByText(MISMATCH, {}, { timeout: 5000 })
    expect(note).toHaveTextContent(
      '「データセットと学習のプロジェクト」の「入力と出力を作る」で作り直してください',
    )
  })

  it('形が同じなら出さない', async () => {
    stubApi('/api/model', null, 404, {
      ...IMAGE_INPUTS,
      inputs: [{ name: 'x', shape: [4, 16], dtype: 'float32', dataset_shape: [null, 16] }],
    })
    renderStage({ project: 'aaaaaaaaaaaa' })
    await inputsReceived()
    expect(screen.queryByText(BAND)).toBeNull()
  })

  it('取得に失敗した間は出さない', async () => {
    stubApi('/api/model', null, 404, 422)
    renderStage({ project: 'aaaaaaaaaaaa' })
    await inputsReceived()
    expect(screen.queryByText(BAND)).toBeNull()
  })

  it('問題を選んでいない間は読まず, 出さない', async () => {
    const none = stubApi('/api/model', null, 404, IMAGE_INPUTS)
    renderStage()
    await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
    expect(none.mock.calls.some(([input]) => String(input).endsWith('/dataset/inputs'))).toBe(false)
    expect(screen.queryByText(BAND)).toBeNull()
  })

  /** 記録した定義 (入力 x [4, 16]) を開いてから, ダイアログを開いて保存先の確認を待つ */
  async function openWithRecorded(inputs: DatasetInputs | number) {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    stubApi('/api/model', null, 404, inputs)
    renderStage({ project: 'aaaaaaaaaaaa' })
    expect(await screen.findByText(/この問題に記録した定義を開きました/)).toBeInTheDocument()
    const dialog = await openProjectDialog()
    const saving = await within(dialog).findByRole('group', { name: '保存先' })
    const data = within(dialog).getByRole('region', {
      name: 'データセットから入力と出力を作る',
      hidden: true,
    })
    return { dialog, saving, data }
  }

  it('式で組み立てる課題では比べず, そのまま保存できる', async () => {
    composedIds = ['aaaaaaaaaaaa']
    const { dialog, saving, data } = await openWithRecorded(IMAGE_INPUTS)
    // 作る欄は出さない (押すと, 式に合う定義の入力がデータセットの入力に替わるため)
    expect(within(data).getByText('不要')).toBeInTheDocument()
    expect(within(data).getByText(/問題の設定で書いた式が決めます/)).toBeInTheDocument()
    expect(within(data).queryByRole('button')).toBeNull()
    expect(screen.queryByText(BAND)).toBeNull()
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    expect(await within(dialog).findByText(/保存しました/)).toBeInTheDocument()
  })

  it('式で組み立てる課題から他の課題に選び替えると, また比べて保存を止める', async () => {
    composedIds = ['aaaaaaaaaaaa']
    const { dialog, data } = await openWithRecorded(IMAGE_INPUTS)
    expect(within(data).getByText('不要')).toBeInTheDocument()
    fireEvent.click(within(dialog).getByText('問題から選ぶ'))
    fireEvent.click(await within(dialog).findByRole('button', { name: /解約の予測/ }))
    await within(data).findByText(/今の定義の入力の形が、データセットと合いません/)
    const saving = await within(dialog).findByRole('group', { name: '保存先' })
    expect(within(saving).getByRole('button', { name: 'この場所に保存' })).toBeDisabled()
    // データセットの欄は, 選び替えた課題の場所
    expect(within(data).getByRole('textbox', { name: 'データセットのフォルダ' })).toHaveValue(
      '/work/bbbbbbbbbbbb/outputs/dataset',
    )
  })

  it('ダイアログでは, 定義の入力がデータセットと合わなければ保存を止め, 理由を出す', async () => {
    const { saving, data } = await openWithRecorded(IMAGE_INPUTS)
    await within(data).findByText(
      '今の定義の入力の形が、データセットと合いません。「入力と出力を作る」で作り直してください。',
    )
    const save = within(saving).getByRole('button', { name: 'この場所に保存' })
    expect(save).toBeDisabled()
    expect(save).toHaveAccessibleDescription(
      'データセットと入力の形が合わないので、このまま保存すると学習が失敗します。先に「入力と出力を作る」を押してください。',
    )
    // 入力と出力を作る手順が次に戻る
    expect(within(data).getByText('次')).toBeInTheDocument()
    fireEvent.click(save)
    expect(
      vi
        .mocked(fetch)
        .mock.calls.some(([, init]) => (init as RequestInit | undefined)?.method === 'PUT'),
    ).toBe(false)
  })

  it.each([
    [
      '合えば押せるようにする',
      {
        ...IMAGE_INPUTS,
        inputs: [{ name: 'x', shape: [4, 16], dtype: 'float32', dataset_shape: [null, 16] }],
      },
      null,
    ],
    ['合わなければ止めたままにする', IMAGE_INPUTS, /^データセットと入力の形が合わないので、/],
    ['読めなければ止めない', 422, null],
  ])(
    'データセットを読んでいる間は保存を止めて理由を出し, 読み終わって%s',
    async (_, inputs, reason) => {
      let open = () => undefined as void
      inputsGate = new Promise<void>((resolve) => (open = resolve))
      const { saving } = await openWithRecorded(inputs)
      const save = within(saving).getByRole('button', { name: 'この場所に保存' })
      expect(save).toBeDisabled()
      expect(save).toHaveAccessibleDescription(
        'データセットと入力の形が合うかを確認しています。合えば「この場所に保存」を押せるようになります。',
      )
      fireEvent.click(save)
      open()
      if (reason === null) await waitFor(() => expect(save).toBeEnabled())
      else await waitFor(() => expect(save).toHaveAccessibleDescription(reason))
      expect(save.hasAttribute('disabled')).toBe(reason !== null)
      // 読んでいる間に押した分は書かない
      expect(vi.mocked(fetch).mock.calls.some(([, init]) => init?.method === 'PUT')).toBe(false)
    },
  )

  it('前に読めなかった後の読み直しの間も, 保存を止める', async () => {
    const { dialog } = await openWithRecorded(IMAGE_INPUTS)
    const save = (from: HTMLElement) =>
      within(from).findByRole('button', { name: 'この場所に保存' })
    const reopen = async (from: HTMLElement) => {
      fireEvent.click(within(from).getByRole('button', { name: '閉じる' }))
      return save(await openProjectDialog())
    }
    const answer = vi.mocked(fetch).getMockImplementation()!
    vi.mocked(fetch).mockImplementation(async (input, init) =>
      String(input).endsWith('/dataset/inputs')
        ? new Response(JSON.stringify({ detail: '読めません' }), { status: 422 })
        : answer(input, init),
    )
    const failed = await reopen(dialog)
    await waitFor(() => expect(failed).toBeEnabled())
    let open = () => undefined as void
    inputsGate = new Promise<void>((resolve) => (open = resolve))
    vi.mocked(fetch).mockImplementation(answer)
    const again = await reopen(screen.getByRole('dialog', { hidden: true }))
    expect(again).toBeDisabled()
    expect(again).toHaveAccessibleDescription(/^データセットと入力の形が合うかを確認しています。/)
    open()
    await waitFor(() =>
      expect(again).toHaveAccessibleDescription(/^データセットと入力の形が合わないので、/),
    )
  })

  it('ダイアログを開き直しても, 定義の入力がデータセットと合えば入力と出力の手順を済みにする', async () => {
    const { dialog, saving, data } = await openWithRecorded({
      ...IMAGE_INPUTS,
      inputs: [{ name: 'x', shape: [4, 16], dtype: 'float32', dataset_shape: [null, 16] }],
    })
    expect(await within(data).findByText('済み')).toBeInTheDocument()
    expect(within(data).queryByText(/データセットと合いません/)).toBeNull()
    const save = within(saving).getByRole('button', { name: 'この場所に保存' })
    expect(save).toBeEnabled()
    // 保存したら, 結果と次の段階へのボタンが見える所までダイアログの中を動かす
    const scroll = vi.spyOn(Element.prototype, 'scrollIntoView')
    fireEvent.click(save)
    await within(dialog).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
    await waitFor(() => expect(scroll).toHaveBeenCalled())
    scroll.mockRestore()
  })

  it('データセットの入力で定義に無い名前は, 違うに数える', async () => {
    stubApi('/api/model', null, 404, {
      ...IMAGE_INPUTS,
      inputs: [
        { name: 'x', shape: [4, 16], dtype: 'float32', dataset_shape: [null, 16] },
        { name: 'mask', shape: [4, 8], dtype: 'float32', dataset_shape: [null, 8] },
      ],
    })
    renderStage({ project: 'aaaaaaaaaaaa' })
    expect(
      await screen.findByText(
        /データセットの入力の形 mask \[バッチ, 8\] と今の定義の入力 mask 無し/,
      ),
    ).toBeVisible()
  })
})

/** 記録した定義 (入力 x [4, 16] を 1 つの部品でつなぐ) */
const RECORDED = {
  format_version: 1,
  name: 'recorded',
  inputs: { x: { shape: [4, 16], ui: { x: 40, y: 160 } } },
  nodes: {
    head: { unit: 'nn.Linear', args: { in_features: 16, out_features: 2 }, inputs: 'x' },
  },
  outputs: { logits: 'head' },
}

/** ML-Studio で選んだ問題だけを替えて描き直す */
function switchProject(view: ReturnType<typeof renderStage>, project: string | null) {
  view.rerender(
    <StageApp
      basename="/model"
      apiBase="/api/model"
      project={project}
      onProjectChange={() => {}}
      onProjectsChange={() => {}}
      embedded
    />,
  )
}

describe('学習済みのモデルの画像の前処理器で書き出したデータセット', () => {
  type Defined = { nodes: Record<string, { params: Record<string, unknown> }> }

  /**
   * ViT-Base を読む定義 (本体, バッチ正規化, 全結合の頭) を開き, 幅の違う DINOv2-small の前処理を
   * かけたデータセットから入力と出力を作る. checked は確認に渡った定義
   *
   * @param infer - DINOv2-small にした定義の確認への応答
   */
  async function makeFromProcessed(infer: () => Response) {
    const port = (name: string) => ({ name, description: '', optional: false, variadic: false })
    const unit = (name: string, params: string[], output = 'out') => ({
      name,
      category: 'test',
      source: 'test',
      description: '',
      params: params.map((param) => ({
        name: param,
        kind: 'int',
        default: null,
        required: true,
        description: '',
        minimum: null,
        maximum: null,
        choices: null,
      })),
      inputs: [port('input')],
      outputs: [port(output)],
      forward_params: [],
      extra_params: false,
      available: true,
      reason: '',
    })
    recordedModels = {
      aaaaaaaaaaaa: {
        ...RECORDED,
        inputs: { pixel_values: { shape: [2, 3, 224, 224], ui: { x: 40, y: 160 } } },
        nodes: {
          backbone: {
            unit: 'hf.AutoVisionModel',
            params: { model_name: 'google/vit-base-patch16-224' },
            inputs: 'pixel_values',
          },
          norm: {
            unit: 'nn.BatchNorm1d',
            params: { num_features: 768 },
            inputs: 'backbone:pooler_output',
          },
          head: {
            unit: 'nn.Linear',
            params: { in_features: 768, out_features: 2 },
            inputs: 'norm',
          },
        },
      },
    }
    const fetchMock = stubApi('/api/model', null, 404, {
      path: '/work/aaaaaaaaaaaa/outputs/dataset',
      inputs: [
        {
          name: 'pixel_values',
          shape: [2, 3, 224, 224],
          dtype: 'float32',
          dataset_shape: [null, 3, 224, 224],
          image_processor: { model: 'facebook/dinov2-small' },
        },
      ],
      task: 'classification',
      outputs: 3,
    })
    const base = fetchMock.getMockImplementation()!
    const checked: Defined[] = []
    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input)
      if (url.endsWith('/units')) {
        return Response.json([
          unit('hf.AutoVisionModel', ['model_name'], 'pooler_output'),
          unit('nn.BatchNorm1d', ['num_features']),
          unit('nn.Linear', ['in_features', 'out_features']),
        ])
      }
      if (url.endsWith('/templates/match')) return Response.json(null)
      if (url.endsWith('/check')) {
        const { spec } = JSON.parse(String(init?.body)) as { spec: Defined }
        checked.push(spec)
        return spec.nodes.backbone?.params.model_name === 'facebook/dinov2-small'
          ? infer()
          : Response.json(CHECKED)
      }
      return base(input, init)
    })
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByText(/この問題に記録した定義を開きました/)
    const dialog = await openProjectDialog()
    const data = within(dialog).getByRole('region', { name: 'データセットから入力と出力を作る' })
    await waitFor(() =>
      expect(within(data).getByRole('textbox', { name: 'データセットのフォルダ' })).toHaveValue(
        '/work/aaaaaaaaaaaa/outputs/dataset',
      ),
    )
    fireEvent.click(within(data).getByRole('button', { name: '入力と出力を作る' }))
    await within(data).findByText(
      'backbone の model_name を、データセットの前処理と同じ facebook/dinov2-small にしました。',
    )
    return { fetchMock, dialog, data, checked }
  }

  /** 形の推定の応答 (本体の幅は 384 で, バッチ正規化で止まる) */
  const narrow = () =>
    Response.json({
      ...CHECKED,
      ok: false,
      nodes: {
        backbone: {
          status: 'ok',
          params: 0,
          trainable: 0,
          outputs: { pooler_output: { kind: 'tensor', shape: [2, 384], dtype: 'float32' } },
        },
      },
    })

  it('入力と出力を作ると, 学習済みのモデルを前処理にそろえ, 後ろの幅をその出力に合わせる', async () => {
    const { data, checked } = await makeFromProcessed(narrow)
    for (const text of ['norm の num_features', 'head の in_features']) {
      expect(
        within(data).getByText(`${text} を、backbone の出力に合わせて 384 にしました。`),
      ).toBeInTheDocument()
    }
    // 画面の定義に入ったかは, 落ち着いた後の確認に渡った定義で見る
    await waitFor(() => {
      const { nodes } = checked.at(-1)!
      expect(nodes.norm!.params).toEqual({ num_features: 384 })
      expect(nodes.head!.params).toEqual({ in_features: 384, out_features: 3 })
    })
  })

  it('学習済みのモデルの名前と 2 つの幅の変更は, 1 回の「元に戻す」で全て戻る', async () => {
    const { fetchMock, dialog } = await makeFromProcessed(narrow)
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    await openAdjust()
    fireEvent.click(screen.getByRole('button', { name: '元に戻す' }))
    // 戻す前の定義はもう無い (入れたときの変更が 1 回にまとまっている)
    expect(screen.getByRole('button', { name: '元に戻す' })).toBeDisabled()
    // 戻った定義は, 学習のプロジェクトに書く中身で見る
    const again = await openProjectDialog()
    const saving = await within(again).findByRole('group', { name: '保存先' })
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    await waitFor(() => {
      const put = fetchMock.mock.calls.find(([, init]) => init?.method === 'PUT')
      const { nodes } = (JSON.parse(String(put?.[1]?.body)) as { spec: Defined }).spec
      expect(nodes.backbone!.params).toEqual({ model_name: 'google/vit-base-patch16-224' })
      expect(nodes.norm!.params).toEqual({ num_features: 768 })
      expect(nodes.head!.params).toEqual({ in_features: 768, out_features: 2 })
    })
  })

  it('形の推定が失敗しても, 幅を変えずに入力と出力は入れる', async () => {
    const { data, checked } = await makeFromProcessed(
      () => new Response(JSON.stringify({ detail: '推定できません' }), { status: 500 }),
    )
    expect(within(data).getByText('済み')).toBeInTheDocument()
    expect(within(data).queryByText(/の出力に合わせて/)).toBeNull()
    expect(within(data).getByText('head の out_features を 3 にしました。')).toBeInTheDocument()
    await waitFor(() => {
      const { nodes } = checked.at(-1)!
      expect(nodes.norm!.params).toEqual({ num_features: 768 })
      expect(nodes.head!.params).toEqual({ in_features: 768, out_features: 3 })
    })
  })
})

describe('問題の設定で選んだ公開のモデルと層', () => {
  type Defined = { nodes: Record<string, { params: Record<string, unknown> }> }
  const EXAMPLE = 'pretrained_layer_audio_classifier'
  const CHOSEN = '問題の設定で選んだモデルと層'
  const WAITING = 'まだ定義に入っていません。'
  const DIFFERENT = '今の定義とは違います。'
  const DATA = 'データセットから入力と出力を作る'
  const SAVE = '学習のプロジェクトに保存'

  /** 「直すところ」から本体のノードを選べるように, 確認の結果にエラーを入れるか */
  let pickable = false
  beforeEach(() => {
    pickable = false
  })

  /** 本体のノードを選び, 層の欄に値を書く (前の値も確かめる) */
  async function writeLayer(before: string, value: string) {
    const fixes = await screen.findByRole('region', { name: '直すところ' })
    fireEvent.click(within(fixes).getByRole('button', { name: /^backbone/ }))
    const detail = await screen.findByRole('complementary', { name: '詳細' })
    const layer = await within(detail).findByLabelText(/^layer/)
    expect(layer).toHaveValue(before)
    fireEvent.change(layer, { target: { value } })
    fireEvent.blur(layer)
    await waitFor(() => expect(band()).toHaveTextContent(DIFFERENT))
  }

  /** 画面の帯 (ダイアログの外. 出ていなければ null) */
  const band = () =>
    screen.queryAllByLabelText(CHOSEN).find((item) => item.role === 'status') ?? null

  /** ダイアログの中の欄 */
  const region = (dialog: HTMLElement, name: string) => within(dialog).getByRole('region', { name })

  /** ダイアログの欄の中の, 選んだモデルと層の注意 */
  const noteIn = (dialog: HTMLElement, name: string) =>
    within(region(dialog, name)).findByRole('note', { name: CHOSEN })

  /** 音声のテンプレート (本体, バッチ正規化, 全結合の頭) の定義. 入力の形はデータセットと同じ */
  const LAYER_TEMPLATE = {
    ...TEMPLATE,
    name: EXAMPLE,
    inputs: { x: { shape: [2, 1, 80000], ui: { x: 40, y: 160 } } },
    nodes: {
      backbone: {
        unit: 'hf.AudioFeatures',
        params: { model_name: 'openai/whisper-base', sampling_rate: 16000 },
        inputs: 'x',
      },
      norm: { unit: 'nn.BatchNorm1d', params: { num_features: 512 }, inputs: 'backbone:summary' },
      head: {
        unit: 'nn.Linear',
        params: { in_features: 512, out_features: 2 },
        inputs: 'norm',
      },
    },
  }

  /** 音声の波形のデータセットの入力 (base は選んだモデルと層) */
  const WAVE_INPUTS: DatasetInputs = {
    path: '/work/aaaaaaaaaaaa/outputs/dataset',
    inputs: [
      { name: 'x', shape: [2, 1, 80000], dtype: 'float32', dataset_shape: [null, 1, 80000] },
    ],
    task: 'classification',
    outputs: 2,
    base: {
      text: 'openai/whisper-tiny の 3 番目の層の後 (層 3)',
      params: {
        backbone: { model_name: 'openai/whisper-tiny', layer: 3, sampling_rate: 16000 },
      },
    },
  }

  /** 選んだモデルと層を入れ, 後ろの幅をその出力に合わせた定義の, ノードの引数 */
  const FILLED = {
    backbone: { model_name: 'openai/whisper-tiny', layer: 3, sampling_rate: 16000 },
    norm: { num_features: 384 },
    head: { in_features: 384, out_features: 2 },
  }

  /** 部品, テンプレート, 選んだ層の形の推定 (幅は 384) に答える API */
  function stubLayers(inputs: DatasetInputs = WAVE_INPUTS, progress: StageProgress | number = 404) {
    const port = (name: string) => ({ name, description: '', optional: false, variadic: false })
    const unit = (name: string, params: string[], outputs = ['out']) => ({
      name,
      category: 'test',
      source: 'test',
      description: '',
      params: params.map((param) => ({
        name: param,
        kind: 'int',
        default: param === 'pretrained' ? true : null,
        required: false,
        description: '',
        minimum: null,
        maximum: null,
        choices: null,
      })),
      inputs: [port('input')],
      outputs: outputs.map(port),
      weights_params: params.filter((param) => param === 'pretrained'),
      forward_params: [],
      extra_params: false,
      available: true,
      reason: '',
    })
    const fetchMock = stubApi('/api/model', EXAMPLE, progress, inputs)
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input)
      if (url.endsWith('/units')) {
        return Response.json([
          unit(
            'hf.AudioFeatures',
            ['model_name', 'revision', 'layer', 'sampling_rate', 'pretrained'],
            ['features', 'summary'],
          ),
          unit('hf.AutoModel', ['model_name', 'revision', 'layer', 'pretrained']),
          unit('nn.BatchNorm1d', ['num_features']),
          unit('nn.Linear', ['in_features', 'out_features']),
        ])
      }
      if (url.endsWith('/names')) {
        // 手順の名前は ML-EDA の表から届く
        const steps = { pretrained_feature_extractor: '特徴の手順', fix_length: '長さの手順' }
        return Response.json({
          tasks: {},
          entries: {},
          kinds: {},
          steps,
          licenses: {},
          states: {},
          args: {},
        })
      }
      if (url.endsWith('/templates/match')) return Response.json(null)
      if (url.endsWith('/examples')) {
        return Response.json([{ name: EXAMPLE, description: '音声のテンプレート', weights: [] }])
      }
      if (url.endsWith(`/examples/${EXAMPLE}`)) {
        return Response.json({ name: EXAMPLE, spec: LAYER_TEMPLATE })
      }
      if (url.endsWith('/check')) {
        const { spec } = JSON.parse(String(init?.body)) as { spec: Defined }
        const issue = { severity: 'error', code: 'odd', location: 'nodes.backbone' }
        const issues = pickable ? [{ ...issue, node: 'backbone', message: 'backbone を選ぶ' }] : []
        if (spec.nodes.backbone?.params.layer !== 3) return Response.json({ ...CHECKED, issues })
        const outputs = { summary: { kind: 'tensor', shape: [2, 384], dtype: 'float32' } }
        return Response.json({
          ...CHECKED,
          issues,
          nodes: { backbone: { status: 'ok', params: 0, trainable: 0, outputs } },
        })
      }
      if (url.endsWith('/models/model') && init?.method === 'PUT') {
        return Response.json({ name: 'model', updated_at: '2026-01-03T00:00:00' })
      }
      return base(input, init)
    })
    return fetchMock
  }

  /** 前の問題「前の月」から引き継いだ定義 (テンプレートの値のまま) も答える API */
  function stubCarried() {
    const fetchMock = stubLayers()
    vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) =>
      String(input).includes('/problems/carried?')
        ? Promise.resolve(Response.json({ name: '前の月', spec: LAYER_TEMPLATE, reason: null }))
        : fetchMock(input, init),
    )
    return fetchMock
  }

  /** テンプレートを開いたダイアログと, 入力と出力の欄 */
  async function openTemplate(inputs?: DatasetInputs, props: Partial<StageAppProps> = {}) {
    const fetchMock = stubLayers(inputs)
    renderStage({ project: 'aaaaaaaaaaaa', ...props })
    const dialog = await openProjectDialog()
    await within(dialog).findByText(new RegExp(`テンプレート ${EXAMPLE} を開きました`))
    const data = region(dialog, DATA)
    await waitFor(() =>
      expect(within(data).getByRole('textbox', { name: 'データセットのフォルダ' })).toHaveValue(
        '/work/aaaaaaaaaaaa/outputs/dataset',
      ),
    )
    return { fetchMock, dialog, data }
  }

  /** 「入力と出力を作る」を押し, 終わるまで待つ */
  async function make(data: HTMLElement) {
    await waitFor(() =>
      expect(within(data).getByRole('button', { name: '入力と出力を作る' })).toBeEnabled(),
    )
    fireEvent.click(within(data).getByRole('button', { name: '入力と出力を作る' }))
    await within(data).findByText('head の out_features を 2 にしました。')
    await within(data).findByText('済み')
  }

  /** 画面の定義を学習のプロジェクトに保存し, 書いた定義のノードの引数を返す */
  async function savedParams(fetchMock: ReturnType<typeof stubApi>, dialog: HTMLElement) {
    const saving = await within(dialog).findByRole('group', { name: '保存先' })
    const button = within(saving).getByRole('button', { name: 'この場所に保存' })
    await waitFor(() => expect(button).toBeEnabled())
    fireEvent.click(button)
    await within(dialog).findByText(/に保存しました。$/)
    const put = fetchMock.mock.calls.filter(([, init]) => init?.method === 'PUT').at(-1)
    const { nodes } = (JSON.parse(String(put?.[1]?.body)) as { spec: Defined }).spec
    return Object.fromEntries(Object.entries(nodes).map(([name, node]) => [name, node.params]))
  }

  it('テンプレートを開いて入力と出力を作ると, 選んだモデルと層が入り, 後ろの幅も合う', async () => {
    const { fetchMock, dialog, data } = await openTemplate()
    // 入力の形は初めからデータセットと同じだが, 値を入れるまでは済みにしない
    const note = await noteIn(dialog, DATA)
    expect(note).toHaveTextContent('openai/whisper-tiny の 3 番目の層の後 (層 3) です。')
    expect(note).toHaveTextContent(`${WAITING}「データセットと学習のプロジェクト」の`)
    // 「入力と出力を作る」で入るので, テンプレートを開き直させない
    expect(within(note).queryByRole('button')).toBeNull()
    expect(within(data).getByText('次')).toBeInTheDocument()
    expect(within(data).queryByText('済み')).toBeNull()
    expect(band()).toHaveTextContent(WAITING)
    await make(data)
    expect(
      within(data).getByText(
        'backbone の layer を、問題の設定で選んだモデルと層に合わせて 3 にしました。',
      ),
    ).toBeInTheDocument()
    expect(within(dialog).queryByRole('note', { name: CHOSEN })).toBeNull()
    expect(band()).toBeNull()
    expect(await savedParams(fetchMock, dialog)).toEqual(FILLED)
    expect(within(dialog).queryByRole('note', { name: CHOSEN })).toBeNull()
  })

  it('入力と出力を作った後は, 同じデータセットをもう一度読まずに保存できる', async () => {
    const { fetchMock, dialog, data } = await openTemplate()
    const reads = () =>
      fetchMock.mock.calls.filter(([input]) => String(input).endsWith('/dataset/inputs')).length
    const save = within(dialog).getByRole('button', { name: 'この場所に保存' })
    await waitFor(() => expect(save).toBeEnabled())
    const before = reads()
    await make(data)
    await waitFor(() => expect(save).toBeEnabled())
    expect(reads()).toBe(before + 1)
  })

  it('読んでいる途中に入力と出力を作ると, 作った形と比べ, 後で終わった古い読みで置き換えない', async () => {
    let open = () => undefined as void
    inputsGate = new Promise<void>((resolve) => (open = resolve))
    const old = WAVE_INPUTS.inputs.map((item) => ({
      ...item,
      shape: [2, 1, 40000],
      dataset_shape: [null, 1, 40000],
    }))
    const { fetchMock, dialog, data } = await openTemplate({ ...WAVE_INPUTS, inputs: old })
    // 読んでいる間に, データセットを作り直した
    const answer = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation(async (input, init) =>
      String(input).endsWith('/dataset/inputs') ? Response.json(WAVE_INPUTS) : answer(input, init),
    )
    await make(data)
    const save = within(dialog).getByRole('button', { name: 'この場所に保存' })
    await waitFor(() => expect(save).toBeEnabled())
    open()
    await inputsReceived()
    expect(save).toBeEnabled()
  })

  it('記録と違う場所から入力と出力を作ると, 形を比べる記録の場所も読み直す', async () => {
    const { fetchMock, dialog, data } = await openTemplate()
    const reads = (path: string) =>
      fetchMock.mock.calls.filter(
        ([input, init]) =>
          String(input).endsWith('/dataset/inputs') &&
          (JSON.parse(String(init?.body)) as { path: string }).path === path,
      ).length
    const save = within(dialog).getByRole('button', { name: 'この場所に保存' })
    await waitFor(() => expect(save).toBeEnabled())
    const before = reads('/work/aaaaaaaaaaaa/outputs/dataset')
    fireEvent.change(within(data).getByRole('textbox', { name: 'データセットのフォルダ' }), {
      target: { value: '/work/other/dataset' },
    })
    await make(data)
    await waitFor(() => expect(save).toBeEnabled())
    expect(reads('/work/other/dataset')).toBe(1)
    expect(reads('/work/aaaaaaaaaaaa/outputs/dataset')).toBe(before + 1)
  })

  it('記録の無い問題では, 形が合えば初めから済みにし, テンプレートの値のまま保存する', async () => {
    const { base: _, ...plain } = WAVE_INPUTS
    const { fetchMock, dialog, data } = await openTemplate(plain)
    await within(data).findByText('済み')
    expect(screen.queryByLabelText(CHOSEN)).toBeNull()
    expect((await savedParams(fetchMock, dialog)).backbone).toEqual(
      LAYER_TEMPLATE.nodes.backbone.params,
    )
    expect(screen.queryByLabelText(CHOSEN)).toBeNull()
  })

  it('例の値のまま保存しても, 入れる手順を済みにせず, 後から入れて保存し直せる', async () => {
    const onStageChange = vi.fn()
    const { fetchMock, dialog, data } = await openTemplate(undefined, {
      onStageChange,
      nextStage: 'train',
    })
    await noteIn(dialog, DATA)
    const saving = region(dialog, SAVE)
    expect(within(saving).queryByRole('note')).toBeNull()
    expect((await savedParams(fetchMock, dialog)).backbone).toEqual(
      LAYER_TEMPLATE.nodes.backbone.params,
    )
    // 保存とボタンは止めず, 同じ文をボタンの上にも出す. 次に押す緑のボタンは入れる方
    const onward = within(saving).getByRole('button', { name: '学習・評価の段階へ' })
    const note = await noteIn(dialog, SAVE)
    expect(note).toHaveTextContent(WAITING)
    expect(note.compareDocumentPosition(onward)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    expect(await noteIn(dialog, DATA)).toHaveTextContent(WAITING)
    expect(within(data).getByText('次')).toBeInTheDocument()
    expect(within(data).queryByText('済み')).toBeNull()
    const primary = () =>
      within(dialog)
        .getAllByRole('button')
        .filter((item) => item.classList.contains('bg-primary-bg'))
        .map((item) => item.textContent)
    expect(primary()).toEqual(['入力と出力を作る'])
    fireEvent.click(onward)
    expect(onStageChange).toHaveBeenCalledWith('train')

    // 後から入れると, 書いたファイルは今の定義でなくなる
    await make(data)
    expect(within(dialog).queryByRole('note', { name: CHOSEN })).toBeNull()
    expect(within(saving).queryByText('済み')).toBeNull()
    expect(within(saving).getByText(/^保存した後に定義が変わりました。/)).toBeInTheDocument()
    expect(within(saving).queryByRole('button', { name: '学習・評価の段階へ' })).toBeNull()
    await waitFor(() => expect(primary()).toEqual(['この場所に保存']))
    expect(await savedParams(fetchMock, dialog)).toEqual(FILLED)
    await within(saving).findByText('済み')
    expect(within(saving).queryByText(/^保存した後に定義が変わりました。/)).toBeNull()
    await waitFor(() => expect(primary()).toEqual(['学習・評価の段階へ']))
  })

  it('前の問題から引き継いだ定義には値を入れず, 違いとテンプレートから始める道をダイアログの中に出す', async () => {
    const fetchMock = stubCarried()
    renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn(), nextStage: 'train' })
    const dialog = await openProjectDialog()
    await within(dialog).findByText(/前の問題「前の月」で選んだモデルの定義を開きました/)
    // 形は初めから合うので済みになるが, 違いは読める
    const note = await noteIn(dialog, DATA)
    expect(note).toHaveTextContent(DIFFERENT)
    expect(note).toHaveTextContent('backbone が openai/whisper-base の最後の層を使います。')
    await within(region(dialog, DATA)).findByText('済み')
    await make(region(dialog, DATA))
    expect((await savedParams(fetchMock, dialog)).backbone).toEqual(
      LAYER_TEMPLATE.nodes.backbone.params,
    )
    // 次の段階へのボタンのすぐ上にも出し, ボタンは止めない
    const after = await noteIn(dialog, SAVE)
    expect(after).toHaveTextContent(DIFFERENT)
    expect(
      within(region(dialog, SAVE)).getByRole('button', { name: '学習・評価の段階へ' }),
    ).toBeEnabled()

    // 勧めるテンプレートから始めると, 選んだモデルと層を入れられる
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    fireEvent.click(
      within(after).getByRole('button', { name: `テンプレート ${EXAMPLE} から始める` }),
    )
    await within(dialog).findByText(new RegExp(`テンプレート ${EXAMPLE} を開きました`))
    expect(await noteIn(dialog, DATA)).toHaveTextContent(WAITING)
    await make(region(dialog, DATA))
    expect(await savedParams(fetchMock, dialog)).toEqual(FILLED)
  })

  it('引き継いだ定義では, データセットを読んでから中を確かめ終わるまで, 保存を続けて止める', async () => {
    let open = () => undefined as void
    let finish = () => undefined as void
    const gate = new Promise<void>((resolve) => (finish = resolve))
    stubCarried()
    const base = globalThis.fetch
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith('/check')) await gate
      return base(input, init)
    })
    inputsGate = new Promise<void>((resolve) => (open = resolve))
    renderStage({ project: 'aaaaaaaaaaaa' })
    const dialog = await openProjectDialog()
    await within(dialog).findByText(/前の問題「前の月」で選んだモデルの定義を開きました/)
    const save = within(dialog).getByRole('button', { name: 'この場所に保存' })
    expect(save).toHaveAccessibleDescription(/^データセットと入力の形が合うかを確認しています。/)
    // 押せるかが変わるたびに控える (読み終わりと確かめ始めの間に, 押せる瞬間が無いことを見るため)
    const states: boolean[] = []
    const watch = new MutationObserver(() => states.push(save.hasAttribute('disabled')))
    watch.observe(save, { attributes: true, attributeFilter: ['disabled'] })
    expect(save).toBeDisabled()
    open()
    await waitFor(() =>
      expect(save).toHaveAccessibleDescription(/^モデルの中で合わない所が無いかを確認しています。/),
    )
    expect(save).toBeDisabled()
    finish()
    await waitFor(() => expect(save).toBeEnabled())
    watch.disconnect()
    expect(states).toEqual([false])
  })

  it('ボタンで開いた引き継いだ定義にも値を入れない', async () => {
    recordedModels = { aaaaaaaaaaaa: { ...TEMPLATE, name: '記録した定義' } }
    const fetchMock = stubCarried()
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByText(/この問題に記録した定義を開きました/)
    const dialog = await openProjectDialog()
    fireEvent.click(
      await within(dialog).findByRole('button', { name: '前の問題のモデルの定義を開く' }),
    )
    await within(dialog).findByText(/前の問題「前の月」で選んだモデルの定義を開きました/)
    expect(await noteIn(dialog, DATA)).toHaveTextContent(DIFFERENT)
    await make(region(dialog, DATA))
    expect((await savedParams(fetchMock, dialog)).backbone).toEqual(
      LAYER_TEMPLATE.nodes.backbone.params,
    )
  })

  it('問題を選ばずに開いた画面でも, ダイアログの中で違いを読める', async () => {
    const fetchMock = stubLayers()
    renderStage()
    const dialog = await openProjectDialog()
    const problems = await within(dialog).findByRole('list', {
      name: '問題の設定の段階で保存した問題',
    })
    fireEvent.click(within(problems).getAllByRole('button')[0]!)
    await within(dialog).findByText(new RegExp(`テンプレート ${EXAMPLE} を開きました`))
    expect(await noteIn(dialog, DATA)).toHaveTextContent(WAITING)
    // 選んだ問題が無いので, 画面の帯は出ない
    expect(band()).toBeNull()
    await savedParams(fetchMock, dialog)
    expect(await noteIn(dialog, SAVE)).toHaveTextContent(WAITING)
    expect(within(region(dialog, DATA)).queryByText('済み')).toBeNull()
  })

  it('問題を選んでいない画面では, 入れられなかった違いを, 閉じた後の通知にも書く', async () => {
    const other = structuredClone(WAVE_INPUTS)
    other.base!.params = { encoder: other.base!.params.backbone! }
    for (const project of [null, 'aaaaaaaaaaaa']) {
      stubLayers(other)
      renderStage({ project })
      const dialog = await openProjectDialog()
      if (project === null) {
        const problems = await within(dialog).findByRole('list', {
          name: '問題の設定の段階で保存した問題',
        })
        fireEvent.click(within(problems).getAllByRole('button')[0]!)
      }
      await within(dialog).findByText(new RegExp(`テンプレート ${EXAMPLE} を開きました`))
      await noteIn(dialog, DATA)
      const data = region(dialog, DATA)
      await make(data)
      // ダイアログの中では, 作った結果に同じ文を重ねない
      expect(within(data).getAllByText(new RegExp(DIFFERENT))).toHaveLength(1)
      fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
      await openAdjust()
      const palette = screen.queryByRole('button', { name: '部品の一覧を開く' })
      if (palette) fireEvent.click(palette)
      const notice = await screen.findByText(/head の out_features を 2 にしました。/)
      if (project === null) expect(notice).toHaveTextContent(DIFFERENT)
      else expect(notice).not.toHaveTextContent(DIFFERENT)
      cleanup()
      window.localStorage.clear()
    }
  })

  it('入れた後に層を例の値へ書き直したら, もう一度作っても戻さない', async () => {
    pickable = true
    const sameModel = structuredClone(WAVE_INPUTS)
    sameModel.base!.params.backbone!.model_name = 'openai/whisper-base'
    const { fetchMock, dialog, data } = await openTemplate(sameModel)
    await noteIn(dialog, DATA)
    await make(data)
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    await writeLayer('3', '')
    const again = await openProjectDialog()
    await noteIn(again, DATA)
    await make(region(again, DATA))
    expect((await savedParams(fetchMock, again)).backbone!.layer ?? null).toBeNull()
  })

  it('例の値のまま保存した後に書き直したノードにも, 値を入れない', async () => {
    pickable = true
    const { fetchMock, dialog } = await openTemplate()
    await noteIn(dialog, DATA)
    await savedParams(fetchMock, dialog)
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    await writeLayer('', '1')
    const again = await openProjectDialog()
    await noteIn(again, DATA)
    await make(region(again, DATA))
    expect((await savedParams(fetchMock, again)).backbone).toEqual({
      ...LAYER_TEMPLATE.nodes.backbone.params,
      layer: 1,
    })
  })

  it('テンプレートを開いたまま別の問題に替えても, その問題に記録した定義には値を入れない', async () => {
    recordedModels = { bbbbbbbbbbbb: LAYER_TEMPLATE }
    stubLayers()
    const view = renderStage({ project: 'aaaaaaaaaaaa' })
    const dialog = await openProjectDialog()
    await within(dialog).findByText(new RegExp(`テンプレート ${EXAMPLE} を開きました`))
    await waitFor(() => expect(band()).toHaveTextContent(WAITING))
    switchProject(view, 'bbbbbbbbbbbb')
    await screen.findByText(/この問題に記録した定義を開きました/)
    await waitFor(() => expect(band()).toHaveTextContent(DIFFERENT))
  })

  it('アプリの保存場所に例の値のまま保存しても待ち, 開き直した定義には値を入れない', async () => {
    const { fetchMock, dialog } = await openTemplate()
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    await openAdjust()
    const answer = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input)
      if (url.endsWith('/models') && !init?.method) {
        return Response.json([{ name: 'mine', updated_at: '2026-01-03T00:00:00', description: '' }])
      }
      if (url.endsWith('/models/mine')) {
        return Response.json({ name: 'mine', spec: { ...LAYER_TEMPLATE, name: 'mine' } })
      }
      return answer(input, init)
    })
    fireEvent.click(screen.getByRole('button', { name: /^保存/ }))
    await screen.findByText(/^model に保存しました。/)
    expect(band()).toHaveTextContent(WAITING)

    // 保存した定義を開く
    fireEvent.click(screen.getByRole('button', { name: '開く' }))
    const opening = await screen.findByRole('dialog', { name: '定義を開く', hidden: true })
    fireEvent.click(await within(opening).findByText('mine'))
    await waitFor(() => expect(band()).toHaveTextContent(DIFFERENT))
    const again = await openProjectDialog()
    await noteIn(again, DATA)
    await make(region(again, DATA))
    expect((await savedParams(fetchMock, again)).backbone).toEqual(
      LAYER_TEMPLATE.nodes.backbone.params,
    )
  })

  it('戻した下書きには値を入れない', async () => {
    putDraft('aaaaaaaaaaaa', LAYER_TEMPLATE.nodes)
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    const { dialog } = await openTemplate()
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    await openAdjust()
    await waitFor(() => expect(band()).toHaveTextContent(WAITING))
    fireEvent.click(screen.getByRole('button', { name: /^下書きを開く/ }))
    await waitFor(() => expect(band()).toHaveTextContent(DIFFERENT))
  })

  it('同梱の例の一覧から開いた例にも入れられる', async () => {
    // 例を開くまでは, 比べる部品の無い白紙
    stubLayers()
    renderStage({ project: 'aaaaaaaaaaaa' })
    await inputsReceived()
    expect(band()).toBeNull()
    fireEvent.click(await screen.findByRole('button', { name: '同梱の例から始める' }))
    fireEvent.click(await screen.findByRole('button', { name: new RegExp(EXAMPLE) }))
    await waitFor(() => expect(band()).toHaveTextContent(WAITING))
  })

  it('形も食い違う間は, 画面の帯では同じ操作の案内を重ねない', async () => {
    const short = structuredClone(WAVE_INPUTS)
    short.inputs[0]!.dataset_shape = [null, 1, 48000]
    const { dialog } = await openTemplate(short)
    expect(await noteIn(dialog, DATA)).toHaveTextContent(WAITING)
    expect(await screen.findByText(/データセットの入力の形 x/)).toBeInTheDocument()
    expect(band()).toBeNull()
  })

  it('データセットを読み直している間と, 読み直しに失敗した後は, 前に読んだ値と比べない', async () => {
    recordedModels = { aaaaaaaaaaaa: LAYER_TEMPLATE }
    const base = stubLayers()
    let open = () => undefined as void
    let gate: Promise<void> | null = null
    let broken = false
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (!String(input).endsWith('/dataset/inputs')) return base(input, init)
      await gate
      return broken ? Response.json({ detail: '読めません' }, { status: 422 }) : base(input, init)
    })
    const pause = () => (gate = new Promise<void>((resolve) => (open = resolve)))
    renderStage({ project: 'aaaaaaaaaaaa' })
    await waitFor(() => expect(band()).not.toBeNull())
    pause()
    // ダイアログを開くと読み直す
    const dialog = await openProjectDialog()
    await waitFor(() => expect(band()).toBeNull())
    open()
    await waitFor(() => expect(band()).not.toBeNull())
    await noteIn(dialog, DATA)

    // 次の読み直しは失敗する
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    broken = true
    pause()
    const again = await openProjectDialog()
    await waitFor(() => expect(band()).toBeNull())
    open()
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50))
    })
    expect(band()).toBeNull()
    expect(within(again).queryByRole('note', { name: CHOSEN })).toBeNull()
  })

  it('前提が不足の間は, 違いを知らせない', async () => {
    recordedModels = { aaaaaaaaaaaa: LAYER_TEMPLATE }
    stubLayers(WAVE_INPUTS, { state: 'blocked', summary: '仕上がっていません', back: 'problem' })
    renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
    await screen.findByRole('region', { name: '前提が不足' })
    await inputsReceived()
    expect(band()).toBeNull()
  })

  it('入れた値を元に戻すと, もう一度入れられる', async () => {
    const { fetchMock, dialog, data } = await openTemplate()
    await noteIn(dialog, DATA)
    await make(data)
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    await openAdjust()
    fireEvent.click(screen.getByRole('button', { name: '元に戻す' }))
    await waitFor(() => expect(band()).toHaveTextContent(WAITING))
    const again = await openProjectDialog()
    await noteIn(again, DATA)
    await make(region(again, DATA))
    expect((await savedParams(fetchMock, again)).backbone).toMatchObject({ layer: 3 })
  })

  it('記録した定義の層が違っていても, 値を変えず, 保存も止めない', async () => {
    recordedModels = { aaaaaaaaaaaa: LAYER_TEMPLATE }
    const fetchMock = stubLayers()
    renderStage({ project: 'aaaaaaaaaaaa' })
    await waitFor(() =>
      expect(band()).toHaveTextContent('backbone が openai/whisper-base の最後の層を使います。'),
    )
    const dialog = await openProjectDialog()
    await noteIn(dialog, DATA)
    const data = region(dialog, DATA)
    await within(data).findByText('済み')
    await make(data)
    expect((await savedParams(fetchMock, dialog)).backbone).toEqual(
      LAYER_TEMPLATE.nodes.backbone.params,
    )
  })

  it('先にデータセットを書き出し直す間は, テンプレートから始めるボタンを出さない', async () => {
    const { nodes } = LAYER_TEMPLATE
    const backbone = { ...nodes.backbone, unit: 'hf.AutoModel' }
    recordedModels = { aaaaaaaaaaaa: { ...LAYER_TEMPLATE, nodes: { ...nodes, backbone } } }
    const other = structuredClone(WAVE_INPUTS)
    other.inputs[0]!.tokenizer = { model: 'other/words' }
    for (const [inputs, buttons] of [
      [WAVE_INPUTS, 1],
      [other, 0],
    ] as const) {
      stubLayers(inputs)
      renderStage({ project: 'aaaaaaaaaaaa' })
      await screen.findByText(/この問題に記録した定義を開きました/)
      const dialog = await openProjectDialog()
      await within(dialog).findByRole('button', { name: `テンプレート ${EXAMPLE} を開く` })
      const note = await noteIn(dialog, DATA)
      expect(note).toHaveTextContent(DIFFERENT)
      expect(within(note).queryAllByRole('button')).toHaveLength(buttons)
      cleanup()
    }
  })

  it('前処理をかけたデータセットでは, 部品の中の前処理と重なることをダイアログの中で知らせる', async () => {
    const extracted = structuredClone(WAVE_INPUTS)
    extracted.inputs[0]!.feature_extractor = { model: 'openai/whisper-tiny' }
    const { dialog } = await openTemplate(extracted)
    const note = await within(region(dialog, DATA)).findByRole('note', {
      name: 'データセットの前処理と重なる部品',
    })
    expect(note).toHaveTextContent('前処理が 2 度')
    await waitFor(() =>
      expect(note).toHaveTextContent(
        '「特徴の手順」を「長さの手順」に替え、データセットを書き出し直してください。',
      ),
    )
    cleanup()
    const plain = await openTemplate()
    await noteIn(plain.dialog, DATA)
    expect(
      within(plain.dialog).queryByRole('note', { name: 'データセットの前処理と重なる部品' }),
    ).toBeNull()
  })
})

describe('ML-Studio で選んだ問題が替わったとき', () => {
  it('問題に記録した定義を開き, 記録の無い問題では白紙で開く', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    stubApi('/api/model')
    const view = renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    expect(await screen.findByText(/この問題に記録した定義を開きました/)).toBeInTheDocument()
    expect(screen.getByText('head')).toBeInTheDocument()
    // 記録の無い問題に替えると, 前の問題の定義を残さず白紙にする
    switchProject(view, 'bbbbbbbbbbbb')
    await waitFor(() => expect(screen.queryByText('head')).toBeNull())
    expect(screen.queryByText(/この問題に記録した定義を開きました/)).toBeNull()
    expect(screen.getByRole('button', { name: '保存' })).toBeInTheDocument()
  })

  it('記録した定義がある別の問題に替えると, その定義を開く', async () => {
    recordedModels = { bbbbbbbbbbbb: RECORDED }
    stubApi('/api/model', 'tabular_mlp')
    const view = renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    const dialog = await openProjectDialog()
    await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    switchProject(view, 'bbbbbbbbbbbb')
    expect(await screen.findByText(/この問題に記録した定義を開きました/)).toBeInTheDocument()
    expect(screen.getByText('head')).toBeInTheDocument()
  })

  it('書きかけの定義は前の問題の下書きに残し, 戻ると聞く', async () => {
    stubApi('/api/model', 'tabular_mlp')
    const view = renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    const dialog = await openProjectDialog()
    await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    expect(screen.getByText('head')).toBeInTheDocument()
    switchProject(view, 'bbbbbbbbbbbb')
    await waitFor(() => expect(screen.queryByText('head')).toBeNull())
    // 替えた先では聞かず, 前の問題の下書きとして 1 つだけ残る
    expect(screen.queryByRole('region', { name: '保存していない定義の下書き' })).toBeNull()
    expect(Object.keys(onlyDraft().spec.nodes)).toEqual(['head'])
    // 前の問題に戻すと, 下書きを戻すかを聞く
    switchProject(view, 'aaaaaaaaaaaa')
    expect(
      await screen.findByRole('region', { name: '保存していない定義の下書き' }),
    ).toBeInTheDocument()
  })
})

describe('素早い切り替えと編集', () => {
  it('A から B へ替えてすぐ A に戻しても, B の下書きに A の定義を書かない', async () => {
    stubApi('/api/model', 'tabular_mlp')
    const view = renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    const dialog = await openProjectDialog()
    await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    switchProject(view, 'bbbbbbbbbbbb')
    switchProject(view, 'aaaaaaaaaaaa')
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50))
    })
    const drafts = Object.values(
      JSON.parse(window.localStorage.getItem('ml-createarchitecture:drafts') ?? '{}') as Record<
        string,
        { project?: string }
      >,
    )
    expect(drafts.some((item) => item.project === 'bbbbbbbbbbbb')).toBe(false)
    // 画面の定義は A のまま
    expect(screen.getByText('head')).toBeInTheDocument()
  })

  /** A の記録した定義を開いてから B に替え, 読む間に入力を足す (読みを止める門を返す) */
  async function editWhileReading() {
    recordedModels = { aaaaaaaaaaaa: RECORDED, bbbbbbbbbbbb: RECORDED }
    const fetchMock = stubApi('/api/model')
    const view = renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    expect(await screen.findByText(/この問題に記録した定義を開きました/)).toBeInTheDocument()
    let open = () => {}
    readGate = new Promise<void>((done) => (open = done))
    switchProject(view, 'bbbbbbbbbbbb')
    // 読む間に入力を足す
    fireEvent.click(screen.getByRole('button', { name: '入力' }))
    expect(screen.getByText('input1')).toBeInTheDocument()
    open()
    expect(
      await screen.findByText(
        /この問題に記録した定義は開いていません \(編集中の定義を残しました\)/,
      ),
    ).toBeInTheDocument()
    return fetchMock
  }

  it('記録を読む間に編集すると, 開かず, 編集を残し画面の定義の問題名を知らせる', async () => {
    await editWhileReading()
    expect(screen.getByText(/画面の定義は問題「総菜を作る量」で作ったものです/)).toBeInTheDocument()
    // 編集した定義が画面に残る
    expect(screen.getByText('input1')).toBeInTheDocument()
    expect(screen.getByText('head')).toBeInTheDocument()
  })

  it('別の問題で作った定義を保存しようとすると, 両方の名前を確かめ, 取り消すと書かない', async () => {
    const fetchMock = await editWhileReading()
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
    const dialog = await openProjectDialog()
    const saving = await within(dialog).findByRole('group', { name: '保存先' })
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    expect(confirm).toHaveBeenCalledWith(
      '画面の定義は問題「総菜を作る量」で作ったものです。問題「解約の予測」に保存しますか。解約の予測 の記録として保存します。',
    )
    const puts = () =>
      fetchMock.mock.calls.filter(([, init]) => (init as RequestInit | undefined)?.method === 'PUT')
    expect(puts()).toHaveLength(0)
    // 決めると書き, 画面の定義は選んだ問題の物になる
    confirm.mockReturnValue(true)
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    await within(dialog).findByText('/work/bbbbbbbbbbbb/models/model.yaml に保存しました。')
    expect(puts()).toHaveLength(1)
    expect(confirm).toHaveBeenCalledTimes(2)
  })

  it('問題を選ぶ前の書きかけは, 選んだ問題に確認なしで保存できる', async () => {
    const fetchMock = stubApi('/api/model')
    const view = renderStage()
    await openAdjust()
    fireEvent.click(await screen.findByRole('button', { name: '入力' }))
    expect(screen.getByText('input1')).toBeInTheDocument()
    switchProject(view, 'aaaaaaaaaaaa')
    expect(
      await screen.findByText(
        'この問題に記録した定義は開いていません (編集中の定義を残しました)。',
      ),
    ).toBeInTheDocument()
    expect(screen.getByText('input1')).toBeInTheDocument()
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true)
    const dialog = await openProjectDialog()
    const saving = await within(dialog).findByRole('group', { name: '保存先' })
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    await within(dialog).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
    expect(confirm).not.toHaveBeenCalled()
    expect(
      fetchMock.mock.calls.some(([, init]) => (init as RequestInit | undefined)?.method === 'PUT'),
    ).toBe(true)
  })
})

describe('2 つ以上のモデルを学ぶ課題', () => {
  const FOLDER = '/work/aaaaaaaaaaaa/models'
  /** 1 つ目のモデル E の部品は head, 2 つ目のモデル G の部品は tail */
  const G_SPEC = {
    format_version: 1,
    name: 'default',
    inputs: { in1: { shape: [2, 8] } },
    nodes: {
      tail: { unit: 'nn.Linear', args: { in_features: 8, out_features: 4 }, inputs: 'in1' },
    },
    outputs: { out: 'tail' },
  }

  /** 直すモデルを選ぶ欄 (開くモデルが替わると作り直されるので, そのたびに探す) */
  const picker = () => screen.getByRole('combobox', { name: '直すモデル' })

  /** 問題 A を, E と G と G を追う T を学ぶ課題にして開く (T の定義はまだ無い) */
  async function openFormula() {
    composedIds = ['aaaaaaaaaaaa']
    recordedModels = { aaaaaaaaaaaa: { ...RECORDED, name: 'default' } }
    networkItems = [
      { name: 'E', path: `${FOLDER}/E.yaml`, mark: null, note: null },
      { name: 'G', path: `${FOLDER}/G.yaml`, mark: null, note: null },
      { name: 'T', path: `${FOLDER}/T.yaml`, mark: 'G を追う', note: 'G と同じにしてください。' },
    ]
    networkModels = { E: { ...RECORDED, name: 'default' }, G: G_SPEC }
    const fetchMock = stubApi('/api/model')
    const view = renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    expect(await screen.findByText(/この問題に記録した定義を開きました/)).toBeInTheDocument()
    await screen.findByRole('combobox', { name: '直すモデル' })
    return { fetchMock, view }
  }

  it('初めのモデルから始め, 選んだモデルの定義を開いて, その定義の場所に保存する', async () => {
    const { fetchMock } = await openFormula()
    expect(picker()).toHaveDisplayValue('E')
    expect(
      within(picker())
        .getAllByRole('option')
        .map((item) => item.textContent),
    ).toEqual(['E', 'G', 'T（G を追う）'])
    expect(screen.getByText('head')).toBeInTheDocument()
    picker().focus()
    fireEvent.change(picker(), { target: { value: 'G' } })
    expect(await screen.findByText(/モデル G の定義を開きました/)).toBeInTheDocument()
    expect(picker()).toHaveFocus()
    expect(picker()).toHaveDisplayValue('G')
    expect(screen.getByText('tail')).toBeInTheDocument()
    expect(screen.queryByText('head')).toBeNull()

    // 別の定義に付けて覚えた「models/ の下の名前」は使わない (書き出した定義は名前が全て default)
    window.localStorage.setItem(
      'ml-createarchitecture:project-model-names',
      JSON.stringify([['default', 'wide']]),
    )
    const dialog = await openProjectDialog()
    const saving = await within(dialog).findByRole('group', { name: '保存先' })
    expect(
      within(saving).getByText('保存先: 学習のプロジェクトの models/G.yaml'),
    ).toBeInTheDocument()
    expect(within(dialog).queryByRole('textbox', { name: 'models/ の下の名前' })).toBeNull()
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    expect(await within(dialog).findByText(`${FOLDER}/G.yaml に保存しました。`)).toBeInTheDocument()
    const put = fetchMock.mock.calls.find(
      ([, init]) => (init as RequestInit | undefined)?.method === 'PUT',
    )
    const body = JSON.parse(String((put![1] as RequestInit).body)) as Record<string, unknown>
    expect(body).toMatchObject({ network: 'G', name: '', target: `${FOLDER}/G.yaml` })
    expect(Object.keys((body.spec as { nodes: object }).nodes)).toEqual(['tail'])
    expect(window.localStorage.getItem('ml-createarchitecture:project-model-names')).toContain(
      'wide',
    )
  })

  it('保存していない変更があれば, 消してよいかを聞いてから切り替える', async () => {
    await openFormula()
    fireEvent.click(screen.getByRole('button', { name: '入力' }))
    expect(screen.getByText('input1')).toBeInTheDocument()
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
    fireEvent.change(picker(), { target: { value: 'G' } })
    expect(confirm).toHaveBeenCalledWith(
      '今の定義に、保存していない変更があります。モデル G を開くと、その変更は消えます。開きますか。',
    )
    expect(picker()).toHaveDisplayValue('E')
    expect(screen.getByText('input1')).toBeInTheDocument()
    confirm.mockReturnValue(true)
    fireEvent.change(picker(), { target: { value: 'G' } })
    expect(await screen.findByText('tail')).toBeInTheDocument()
    expect(screen.queryByText('input1')).toBeNull()
    // 変更が無ければ聞かない
    fireEvent.change(picker(), { target: { value: 'E' } })
    expect(await screen.findByText('head')).toBeInTheDocument()
    expect(confirm).toHaveBeenCalledTimes(2)
  })

  it('読む間に定義を変えたら開かず, 変えた定義を残す', async () => {
    await openFormula()
    let open = () => {}
    readGate = new Promise<void>((done) => (open = done))
    fireEvent.change(picker(), { target: { value: 'G' } })
    fireEvent.click(screen.getByRole('button', { name: '入力' }))
    open()
    expect(await screen.findByText(/モデル G は開いていません/)).toBeInTheDocument()
    expect(picker()).toHaveDisplayValue('E')
    expect(screen.getByText('input1')).toBeInTheDocument()
  })

  it('定義がまだ無いモデルは白紙で開き, 守ることを添える. 読めないモデルは開かない', async () => {
    await openFormula()
    fireEvent.change(picker(), { target: { value: 'T' } })
    expect(await screen.findByText(/モデル T の定義は、まだありません/)).toBeInTheDocument()
    expect(picker()).toHaveDisplayValue('T（G を追う）')
    expect(picker()).toHaveAccessibleDescription('G と同じにしてください。')
    expect(screen.queryByText('head')).toBeNull()
    networkItems = networkItems.slice(0, 1)
    fireEvent.change(picker(), { target: { value: 'G' } })
    expect(
      await screen.findByText('モデル G の定義を開けませんでした。モデルがありません。'),
    ).toBeInTheDocument()
    expect(picker()).toHaveDisplayValue('T（G を追う）')
  })

  it('下書きを開くと, 下書きのモデルに戻る', async () => {
    const { view } = await openFormula()
    fireEvent.change(picker(), { target: { value: 'G' } })
    expect(await screen.findByText('tail')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '入力' }))
    view.unmount()
    renderStage({ project: 'aaaaaaaaaaaa' })
    const band = await screen.findByRole('region', { name: '保存していない定義の下書き' })
    await screen.findByRole('combobox', { name: '直すモデル' })
    expect(picker()).toHaveDisplayValue('E')
    fireEvent.click(within(band).getByRole('button', { name: '下書きを開く' }))
    expect(picker()).toHaveDisplayValue('G')
    const dialog = await openProjectDialog()
    expect(
      await within(dialog).findByText('保存先: 学習のプロジェクトの models/G.yaml'),
    ).toBeInTheDocument()
  })

  it('問題を替えて戻ると, 初めのモデルを開く', async () => {
    const { view } = await openFormula()
    fireEvent.change(picker(), { target: { value: 'G' } })
    expect(await screen.findByText('tail')).toBeInTheDocument()
    switchProject(view, 'bbbbbbbbbbbb')
    await waitFor(() => expect(screen.queryByText('tail')).toBeNull())
    expect(screen.queryByRole('combobox', { name: '直すモデル' })).toBeNull()
    switchProject(view, 'aaaaaaaaaaaa')
    expect(await screen.findByText('head')).toBeInTheDocument()
    expect(await screen.findByRole('combobox', { name: '直すモデル' })).toHaveDisplayValue('E')
  })

  it('モデルが 1 つの課題では, 選ぶ欄を出さず, 今までの保存の欄を出す', async () => {
    composedIds = ['aaaaaaaaaaaa']
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    networkItems = [{ name: 'u', path: `${FOLDER}/u.yaml`, mark: null, note: null }]
    stubApi('/api/model')
    renderStage({ project: 'aaaaaaaaaaaa' })
    expect(await screen.findByText(/この問題に記録した定義を開きました/)).toBeInTheDocument()
    const dialog = await openProjectDialog()
    await within(dialog).findByText('保存先: 学習のプロジェクトの models/u.yaml')
    expect(within(dialog).getByRole('textbox', { name: 'models/ の下の名前' })).toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: '直すモデル', hidden: true })).toBeNull()
  })
})

/** 別の画面で書いたものとしてブラウザに置く, 問題の下書き */
function putDraft(project: string | null, nodes: object, part?: string) {
  const tab = `other-tab${project === null ? '' : `:project:${project}`}`
  const drafts = JSON.parse(
    window.localStorage.getItem('ml-createarchitecture:drafts') ?? '{}',
  ) as Record<string, object>
  drafts[tab] = {
    spec: {
      format_version: 1,
      name: 'draft',
      inputs: { x: { shape: [4, 16] } },
      nodes,
      outputs: {},
    },
    fileName: 'draft',
    ownFile: null,
    ...(project !== null ? { project } : {}),
    ...(part !== undefined ? { part } : {}),
    time: new Date().toISOString(),
    tab,
  }
  window.localStorage.setItem('ml-createarchitecture:drafts', JSON.stringify(drafts))
}

describe('段階を開き直したとき', () => {
  const DRAFT_NODES = { drafted: { unit: 'nn.ReLU', args: {}, inputs: 'x' } }
  const BAND = { name: '保存していない定義の下書き' }

  it('下書きがあっても記録した定義を開き, 「下書きを開く」を押したときだけ置き換える', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    putDraft('aaaaaaaaaaaa', DRAFT_NODES)
    stubApi('/api/model')
    renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    expect(await screen.findByText(/この問題に記録した定義を開きました/)).toBeInTheDocument()
    expect(screen.getByText('head')).toBeInTheDocument()
    const band = screen.getByRole('region', BAND)
    expect(screen.queryByText('drafted')).toBeNull()
    fireEvent.click(within(band).getByRole('button', { name: '下書きを開く' }))
    expect(await screen.findByText('drafted')).toBeInTheDocument()
    expect(screen.queryByText('head')).toBeNull()
  })

  it('別の問題の下書きと問題の無い下書きは帯に出さない', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    putDraft('bbbbbbbbbbbb', DRAFT_NODES)
    putDraft(null, DRAFT_NODES)
    stubApi('/api/model')
    renderStage({ project: 'aaaaaaaaaaaa' })
    expect(await screen.findByText(/この問題に記録した定義を開きました/)).toBeInTheDocument()
    expect(screen.queryByRole('region', BAND)).toBeNull()
  })

  it('段に分けた問題では, 選んだ段の下書きだけを帯に出す', async () => {
    putDraft('aaaaaaaaaaaa', DRAFT_NODES, '段 1')
    stubApi('/api/model')
    const view = renderStage({ project: 'aaaaaaaaaaaa', part: '段 2' })
    await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
    expect(screen.queryByRole('region', BAND)).toBeNull()
    view.unmount()
    renderStage({ project: 'aaaaaaaaaaaa', part: '段 1' })
    expect(await screen.findByRole('region', BAND)).toBeInTheDocument()
  })

  it('この画面の下書きを帯で聞いている間に編集して問題を替えると, 下書きを上書きせず別に残す', async () => {
    // この画面の目印に置いた, 問題 A の下書き
    const own = draftKey({ project: 'aaaaaaaaaaaa', part: null })
    window.localStorage.setItem(
      'ml-createarchitecture:drafts',
      JSON.stringify({
        [own]: {
          spec: {
            format_version: 1,
            name: 'draft',
            inputs: { x: { shape: [4, 16] } },
            nodes: DRAFT_NODES,
            outputs: {},
          },
          fileName: 'draft',
          ownFile: null,
          project: 'aaaaaaaaaaaa',
          time: new Date(Date.now() - 60_000).toISOString(),
          tab: own,
        },
      }),
    )
    stubApi('/api/model')
    const view = renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    expect(await screen.findByRole('region', BAND)).toBeInTheDocument()
    // 帯で聞いている間の編集
    fireEvent.click(await screen.findByRole('button', { name: '入力' }))
    switchProject(view, 'bbbbbbbbbbbb')
    await waitFor(() => expect(screen.queryByText('input1')).toBeNull())
    const drafts = JSON.parse(
      window.localStorage.getItem('ml-createarchitecture:drafts') ?? '{}',
    ) as Record<string, { project?: string; spec: { inputs: object; nodes: object } }>
    // 前の下書きはそのまま. 聞いている間の編集は同じ問題の別の目印に残る
    expect(Object.keys(drafts[own]!.spec.nodes)).toEqual(['drafted'])
    const aside = Object.entries(drafts).filter(([key]) => key !== own)
    expect(aside.map(([, item]) => item.project)).toEqual(['aaaaaaaaaaaa'])
    expect(Object.keys(aside[0]![1].spec.inputs).sort()).toEqual(['input1', 'x'])
  })

  it('帯で聞いている間に保存すると帯を閉じ, 編集して開き直しても前の下書きを聞かない', async () => {
    putDraft('aaaaaaaaaaaa', DRAFT_NODES)
    stubApi('/api/model', 'tabular_mlp')
    const first = renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    expect(await screen.findByRole('region', BAND)).toBeInTheDocument()
    const dialog = await openProjectDialog()
    await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
    const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    expect(screen.queryByRole('region', BAND)).toBeNull()
    // 保存した後に入力を足してからの, 段階の移動
    fireEvent.click(screen.getByRole('button', { name: '入力' }))
    first.unmount()
    // 残る下書きは保存した後の変更の分だけ (別の目印の下書きは無し)
    expect(Object.keys(onlyDraft().spec.inputs).sort()).toEqual(['input1', 'x'])
    renderStage({ project: 'aaaaaaaaaaaa' })
    const band = await screen.findByRole('region', BAND)
    fireEvent.click(within(band).getByRole('button', { name: '下書きを開く' }))
    await openAdjust()
    expect(await screen.findByText('input1')).toBeInTheDocument()
    expect(screen.queryByText('drafted')).toBeNull()
  })
})

describe('StageApp', () => {
  it('API を全て apiBase の下に呼ぶ', async () => {
    const fetchMock = stubApi()
    renderStage()
    await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
    await waitFor(() =>
      expect(fetchMock.mock.calls.some(([input]) => String(input) === '/api/model/check')).toBe(
        true,
      ),
    )
    const urls = fetchMock.mock.calls.map(([input]) => String(input))
    for (const url of urls) expect(url.startsWith('/api/model/')).toBe(true)
  })

  it('embedded ではアプリの名前とライトモードとダークモードの切り替えを出さず, html のクラスを書き換えない', async () => {
    stubApi()
    document.documentElement.classList.add('dark')
    renderStage()
    await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
    expect(screen.queryByText('ML-CreateArchitecture')).not.toBeInTheDocument()
    // 見出し (h1) は段階の名前で, ML-Studio に載せたときも 1 つ
    expect(screen.getAllByRole('heading', { level: 1 }).map((item) => item.textContent)).toEqual([
      'モデルの作成・選定',
    ])
    expect(screen.queryByRole('button', { name: 'ダークモード' })).not.toBeInTheDocument()
    // ML-Studio が html のクラスを替えると, キャンバスのライトモードとダークモード (React Flow の colorMode) も替わり,
    // 部品は html のクラスを反映しない
    await openAdjust()
    const canvas = document.querySelector('.react-flow')!
    expect(canvas).toHaveClass('dark')
    document.documentElement.classList.remove('dark')
    await waitFor(() => expect(canvas).not.toHaveClass('dark'))
    expect(document.documentElement.classList.contains('dark')).toBe(false)
    document.documentElement.classList.add('dark')
    await waitFor(() => expect(canvas).toHaveClass('dark'))
  })

  it('読むだけの明暗は html のクラスを書き換えず, ML-Studio の切り替えを読み直す', async () => {
    function Shown() {
      return <p>{useTheme().theme}</p>
    }
    render(
      <ThemeProvider readOnly>
        <Shown />
      </ThemeProvider>,
    )
    expect(screen.getByText('light')).toBeInTheDocument()
    expect(document.documentElement.classList.contains('dark')).toBe(false)
    document.documentElement.classList.add('dark')
    expect(await screen.findByText('dark')).toBeInTheDocument()
    document.documentElement.classList.remove('dark')
    expect(await screen.findByText('light')).toBeInTheDocument()
  })

  it('project を渡すと, その問題の設定の保存先とデータセットを既定にし, 同じ値は知らせない', async () => {
    const fetchMock = stubApi()
    const { onProjectChange } = renderStage({ project: 'aaaaaaaaaaaa' })
    const dialog = await openProjectDialog()
    const note = await within(dialog).findByRole('region', { name: '選んだ問題' })
    expect(within(note).getByText(/総菜を作る量/)).toBeInTheDocument()
    // 問題の識別子は画面の文に出さない
    expect(note).not.toHaveTextContent('aaaaaaaaaaaa')
    await waitFor(() =>
      expect(within(dialog).getByRole('textbox', { name: 'データセットのフォルダ' })).toHaveValue(
        '/work/aaaaaaaaaaaa/outputs/dataset',
      ),
    )
    expect(within(dialog).getByRole('textbox', { name: '学習のプロジェクトか問題' })).toHaveValue(
      `${ROOT}/aaaaaaaaaaaa/problem.yaml`,
    )
    expect(within(dialog).getByText('/work/aaaaaaaaaaaa/models/model.yaml')).toBeInTheDocument()
    const targets = fetchMock.mock.calls.filter(
      ([input]) => String(input) === '/api/model/project/target',
    )
    expect(targets).toHaveLength(1)
    expect(onProjectChange).not.toHaveBeenCalled()
  })

  it('URL の dialog=project で保存の枠を開いて始め, 引数だけを URL から外す', async () => {
    stubApi()
    window.history.replaceState(
      { idx: 3 },
      '',
      '/model/?q=a+b%7e&dialog=project&project=aaaaaaaaaaaa#x',
    )
    try {
      renderStage({ project: 'aaaaaaaaaaaa' })
      const dialog = await screen.findByRole('dialog', {
        name: 'データセットと学習のプロジェクト',
        hidden: true,
      })
      expect(await within(dialog).findByRole('region', { name: '選んだ問題' })).toBeInTheDocument()
      // パス, 他の引数 (書き方も), 位置の目印と履歴の状態は保つ
      expect(`${window.location.pathname}${window.location.search}${window.location.hash}`).toBe(
        '/model/?q=a+b%7e&project=aaaaaaaaaaaa#x',
      )
      expect(window.history.state).toEqual({ idx: 3 })
    } finally {
      window.history.replaceState(null, '', '/')
    }
  })

  it('URL で開いた保存の枠は, 記録した定義を読んで上の操作が作り直されても開いたまま', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    recordedName = 'cnn'
    let open = () => {}
    readGate = new Promise<void>((done) => (open = done))
    stubApi()
    window.history.replaceState(null, '', '/model/?dialog=project')
    try {
      renderStage({ project: 'aaaaaaaaaaaa' })
      await openAdjust()
      await screen.findByRole('dialog', { name: 'データセットと学習のプロジェクト', hidden: true })
      open()
      expect(await screen.findByText(/この問題に記録した定義を開きました/)).toBeInTheDocument()
      // 保存する名前の欄が記録の名前で作り直された後も開いたまま
      expect(screen.getByDisplayValue('cnn')).toBeInTheDocument()
      // 画面の上の操作 (Toolbar) を作り直すとダイアログも新しく作られる. 描画した直後は, まだ
      // 開いていない (showModal は描画した後の effect で呼ぶ). そのため, 開くまで待つ. 開く前の
      // ダイアログは名前を持たない
      const dialog = await screen.findByRole('dialog', {
        name: 'データセットと学習のプロジェクト',
        hidden: true,
      })
      // 閉じたら, 作り直されても開き直さない. 開く前のダイアログは名前が空なので, 名前で探すと
      // 見つからない. そのため, 名前を指定せずにダイアログそのものが無いことを確認する
      fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
      await waitFor(() => expect(screen.queryByRole('dialog', { hidden: true })).toBeNull())
    } finally {
      window.history.replaceState(null, '', '/')
    }
  })

  it('同じ段階の中で移る popstate で保存の枠を開き, 編集中の定義を残す', async () => {
    stubApi()
    window.history.replaceState(null, '', '/model/?project=aaaaaaaaaaaa')
    try {
      renderStage({ project: 'aaaaaaaaaaaa' })
      await openAdjust()
      fireEvent.click(await screen.findByRole('button', { name: '入力' }))
      expect(screen.getByText('input1')).toBeInTheDocument()
      act(() => {
        window.history.pushState(null, '', '/model/?project=aaaaaaaaaaaa&dialog=project')
        window.dispatchEvent(new PopStateEvent('popstate'))
      })
      expect(
        await screen.findByRole('dialog', {
          name: 'データセットと学習のプロジェクト',
          hidden: true,
        }),
      ).toBeInTheDocument()
      expect(screen.getByText('input1')).toBeInTheDocument()
      expect(window.location.search).toBe('?project=aaaaaaaaaaaa')
    } finally {
      window.history.replaceState(null, '', '/')
    }
  })

  it('URL に dialog が無いか知らない値なら保存の枠を開かない', async () => {
    stubApi()
    window.history.replaceState(null, '', '/model/?dialog=other')
    try {
      renderStage()
      await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
      expect(
        screen.queryByRole('dialog', { name: 'データセットと学習のプロジェクト', hidden: true }),
      ).not.toBeInTheDocument()
      expect(window.location.search).toBe('?dialog=other')
    } finally {
      window.history.replaceState(null, '', '/')
    }
  })

  it('使えない問題の設定は理由を出し, 保存場所に無い識別子は無いと出す', async () => {
    stubApi()
    const { rerender } = renderStage({ project: 'cccccccccccc' })
    const dialog = await openProjectDialog()
    expect(
      await within(dialog).findByText(/学習のプロジェクトを書き出していません。下の一覧か欄/),
    ).toBeInTheDocument()
    expect(within(dialog).getByRole('textbox', { name: '学習のプロジェクトか問題' })).toHaveValue(
      '',
    )
    rerender(
      <StageApp
        basename="/model"
        apiBase="/api/model"
        project="dddddddddddd"
        onProjectChange={() => {}}
        onProjectsChange={() => {}}
        embedded
      />,
    )
    expect(
      await within(dialog).findByText(/問題の保存場所.*に問題 dddddddddddd はありません。/),
    ).toBeInTheDocument()
  })

  it('一覧から別の問題の設定を選ぶと, その識別子を 1 度だけ知らせる', async () => {
    stubApi()
    const { onProjectChange } = renderStage({ project: 'aaaaaaaaaaaa' })
    const dialog = await openProjectDialog()
    await waitFor(() =>
      expect(within(dialog).getByRole('textbox', { name: '学習のプロジェクトか問題' })).toHaveValue(
        `${ROOT}/aaaaaaaaaaaa/problem.yaml`,
      ),
    )
    fireEvent.click(within(dialog).getByRole('button', { name: /解約の予測/ }))
    await waitFor(() => expect(onProjectChange).toHaveBeenCalledWith('bbbbbbbbbbbb'))
    expect(within(dialog).getByRole('textbox', { name: 'データセットのフォルダ' })).toHaveValue(
      '/work/bbbbbbbbbbbb/outputs/dataset',
    )
    expect(onProjectChange).toHaveBeenCalledTimes(1)
  })

  it('StrictMode でも, 別の問題の設定を選んだ通知は 1 度だけ', async () => {
    stubApi()
    const onProjectChange = vi.fn()
    render(
      <StrictMode>
        <StageApp
          basename="/model"
          apiBase="/api/model"
          project="aaaaaaaaaaaa"
          onProjectChange={onProjectChange}
          onProjectsChange={() => {}}
          embedded
        />
      </StrictMode>,
    )
    const dialog = await openProjectDialog()
    fireEvent.click(await within(dialog).findByRole('button', { name: /解約の予測/ }))
    await waitFor(() => expect(onProjectChange).toHaveBeenCalledWith('bbbbbbbbbbbb'))
    expect(onProjectChange).toHaveBeenCalledTimes(1)
  })

  it('ML-Studio が知らせた値を返しても入れ直さず, 保存場所の外の場所では知らせない', async () => {
    const fetchMock = stubApi()
    const onProjectChange = vi.fn()
    const props = {
      basename: '/model',
      apiBase: '/api/model',
      onProjectChange,
      onProjectsChange: () => {},
      embedded: true,
    }
    const { rerender } = render(<StageApp {...props} project="aaaaaaaaaaaa" />)
    const dialog = await openProjectDialog()
    const field = within(dialog).getByRole('textbox', { name: '学習のプロジェクトか問題' })
    await waitFor(() => expect(field).toHaveValue(`${ROOT}/aaaaaaaaaaaa/problem.yaml`))
    fireEvent.click(within(dialog).getByRole('button', { name: /解約の予測/ }))
    await waitFor(() => expect(onProjectChange).toHaveBeenCalledWith('bbbbbbbbbbbb'))
    // ML-Studio が受け取った値を返す (同じ保存先を確かめ直さない)
    rerender(<StageApp {...props} project="bbbbbbbbbbbb" />)
    await waitFor(() => expect(field).toHaveValue(`${ROOT}/bbbbbbbbbbbb/problem.yaml`))
    const count = () =>
      fetchMock.mock.calls.filter(([input]) => String(input) === '/api/model/project/target').length
    expect(count()).toBe(2)

    // 保存場所の外のプロジェクトを書いて確かめても知らせない
    fireEvent.change(field, { target: { value: '/backup/bbbbbbbbbbbb' } })
    fireEvent.click(within(dialog).getByRole('button', { name: '保存先を確認する' }))
    expect(
      await within(dialog).findByText('/backup/bbbbbbbbbbbb/models/model.yaml'),
    ).toBeInTheDocument()
    expect(count()).toBe(3)
    expect(onProjectChange).toHaveBeenCalledTimes(1)
  })

  it('一覧を読み込み済みで開き直しても, ML-Studio の問題の設定を既定にする', async () => {
    stubApi()
    renderStage({ project: 'aaaaaaaaaaaa' })
    let dialog = await openProjectDialog()
    const dataset = () => within(dialog).getByRole('textbox', { name: 'データセットのフォルダ' })
    await waitFor(() => expect(dataset()).toHaveValue('/work/aaaaaaaaaaaa/outputs/dataset'))
    fireEvent.change(dataset(), { target: { value: '/other' } })
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    await waitFor(() => expect(dialog).not.toBeInTheDocument())
    // 保存した場所からでなく, ML-Studio の問題の設定から入ることを見るため, 保存した場所を替える
    window.localStorage.setItem('ml-createarchitecture:project-path', '/remembered')
    window.localStorage.setItem('ml-createarchitecture:dataset-path', '/remembered')
    dialog = await openProjectDialog()
    await waitFor(() => expect(dataset()).toHaveValue('/work/aaaaaaaaaaaa/outputs/dataset'))
    expect(within(dialog).getByRole('textbox', { name: '学習のプロジェクトか問題' })).toHaveValue(
      `${ROOT}/aaaaaaaaaaaa/problem.yaml`,
    )
  })

  it('知らせた値を ML-Studio が受け付けず, 後で ML-Studio がその値に選び直したら入れる', async () => {
    stubApi()
    const onProjectChange = vi.fn()
    const props = {
      basename: '/model',
      apiBase: '/api/model',
      onProjectChange,
      onProjectsChange: () => {},
      embedded: true,
    }
    const { rerender } = render(<StageApp {...props} project="aaaaaaaaaaaa" />)
    const dialog = await openProjectDialog()
    const field = within(dialog).getByRole('textbox', { name: '学習のプロジェクトか問題' })
    await waitFor(() => expect(field).toHaveValue(`${ROOT}/aaaaaaaaaaaa/problem.yaml`))
    // B を選んで知らせ (ML-Studio は受け付けない), A に戻す (ML-Studio での選択と同じなので知らせない)
    fireEvent.click(within(dialog).getByRole('button', { name: /解約の予測/ }))
    await waitFor(() => expect(field).toHaveValue(`${ROOT}/bbbbbbbbbbbb/problem.yaml`))
    fireEvent.click(within(dialog).getByRole('button', { name: /総菜を作る量/ }))
    await waitFor(() => expect(field).toHaveValue(`${ROOT}/aaaaaaaaaaaa/problem.yaml`))
    // 同じ保存先を確かめ直しても知らせない
    fireEvent.click(within(dialog).getByRole('button', { name: '保存先を確認する' }))
    await within(dialog).findByText('/work/aaaaaaaaaaaa/models/model.yaml')
    expect(onProjectChange.mock.calls).toEqual([['bbbbbbbbbbbb']])
    // ML-Studio が B に選び直すと入れる
    rerender(<StageApp {...props} project="bbbbbbbbbbbb" />)
    await waitFor(() => expect(field).toHaveValue(`${ROOT}/bbbbbbbbbbbb/problem.yaml`))
    expect(within(dialog).getByRole('textbox', { name: 'データセットのフォルダ' })).toHaveValue(
      '/work/bbbbbbbbbbbb/outputs/dataset',
    )
    expect(onProjectChange).toHaveBeenCalledTimes(1)
  })

  it('実験の定義のコピーの場所の欄を, ML-Studio の問題の設定のプロジェクトにする', async () => {
    stubApi()
    renderStage({ project: 'bbbbbbbbbbbb' })
    await openAdjust()
    fireEvent.click(await screen.findByRole('button', { name: '開く' }))
    const dialog = await screen.findByRole('dialog', { name: '定義を開く', hidden: true })
    await waitFor(() =>
      expect(within(dialog).getByRole('textbox', { name: '学習のプロジェクトか問題' })).toHaveValue(
        '/work/bbbbbbbbbbbb',
      ),
    )
  })

  it('ML-Studio の問題のテンプレートを開くと部品の一覧を畳み, 1 回の操作で開ける', async () => {
    // 広い画面 (部品の一覧を開いた状態で始まる)
    const width = window.innerWidth
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1280 })
    try {
      stubApi('/api/model', 'tabular_mlp')
      renderStage({ project: 'aaaaaaaaaaaa' })
      await openAdjust()
      expect(
        await screen.findByRole('button', { name: '部品の一覧を畳む', hidden: true }),
      ).toBeInTheDocument()
      const dialog = await openProjectDialog()
      await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
      expect(
        within(dialog).getByText(/このテンプレートがおすすめの形なので、部品の一覧は畳みました/),
      ).toBeInTheDocument()
      fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
      const open = await screen.findByRole('button', { name: '部品の一覧を開く' })
      expect(open).toHaveAttribute('aria-expanded', 'false')
      fireEvent.click(open)
      expect(screen.getByRole('button', { name: '部品の一覧を畳む' })).toHaveAttribute(
        'aria-expanded',
        'true',
      )
    } finally {
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: width })
    }
  })

  it('学習のプロジェクトに保存してから外すと下書きを残さず, 戻すと下書きを聞かない', async () => {
    stubApi('/api/model', 'tabular_mlp')
    const first = renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    const dialog = await openProjectDialog()
    // 新しく始める定義なので, ML-Studio の問題の設定のテンプレートを開く (保存していない変更になる)
    await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
    const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
    // 学習のプロジェクトに書いたので目印 (*) は出さず, 学習のプロジェクトに保存済みと出す
    expect(screen.getByRole('button', { name: '保存' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '保存 *' })).not.toBeInTheDocument()
    expect(screen.getByText('学習のプロジェクトに保存済み')).toBeInTheDocument()
    // 段階を移る (部品が外される) と, 書いたものと同じ定義は下書きに書かない
    first.unmount()
    const drafts = JSON.parse(
      window.localStorage.getItem('ml-createarchitecture:drafts') ?? '{}',
    ) as object
    expect(Object.keys(drafts)).toHaveLength(0)
    // 段階に戻っても下書きを戻すかを聞かない
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
    expect(
      screen.queryByRole('region', { name: '保存していない定義の下書き' }),
    ).not.toBeInTheDocument()
  })

  it('テンプレートを開かなかった理由は, 学習のプロジェクトに保存した後の定義に合わせて出し直す', async () => {
    stubApi('/api/model', 'tabular_mlp')
    renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
    // 定義を変えてから開くと, 保存していない変更があるのでテンプレートは開かない
    fireEvent.click(screen.getByRole('button', { name: '入力' }))
    const dialog = await openProjectDialog()
    const template = await within(dialog).findByRole('region', { name: '役割に合うテンプレート' })
    await within(template).findByText(/保存していない変更があるので開いていません/)
    const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
    // 保存したので, 保存していない変更は無い. 部品の無い定義を書いたので, 理由は保存先の定義になる
    expect(within(template).queryByText(/保存していない変更/)).toBeNull()
    expect(
      within(template).getByText(/保存先に定義が既にあるので開いていません/),
    ).toBeInTheDocument()
  })

  it('保存の間に別の問題を選ぶと, 書いた保存先の印を新しい保存先に付けない', async () => {
    const fetchMock = stubApi('/api/model', 'tabular_mlp')
    // 保存の応答を止めておき, その間に別の問題の設定を選ぶ
    let release = () => {}
    const held = new Promise<void>((resolve) => {
      release = resolve
    })
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation(async (input, init) => {
      if (String(input) === '/api/model/project/model' && init?.method === 'PUT') await held
      return base(input, init)
    })
    renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
    fireEvent.click(screen.getByRole('button', { name: '入力' }))
    const dialog = await openProjectDialog()
    const template = await within(dialog).findByRole('region', { name: '役割に合うテンプレート' })
    await within(template).findByText(/保存していない変更があるので開いていません/)
    const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    await within(saving).findByRole('button', { name: '保存しています…' })
    // まだ定義の無い別の問題の保存先を確かめてから, 前の保存が終わる
    fireEvent.click(within(dialog).getByRole('button', { name: /解約の予測/ }))
    await waitFor(() =>
      expect(within(dialog).getByRole('textbox', { name: 'データセットのフォルダ' })).toHaveValue(
        '/work/bbbbbbbbbbbb/outputs/dataset',
      ),
    )
    release()
    await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
    // 保存したので変更は無く, 部品の無い定義. 新しい保存先には定義が無いので, そのまま開けると出す
    const note = within(dialog).getByRole('region', { name: '役割に合うテンプレート' })
    expect(within(note).queryByText(/保存先に定義が既にある/)).toBeNull()
    expect(
      within(note).getByText(/今は新しく始める定義なので、押すとそのまま開きます/),
    ).toBeInTheDocument()
  })

  it('学習のプロジェクトに保存した直後は, 前のファイルの文でなく今保存した通知を出す', async () => {
    const fetchMock = stubApi('/api/model', 'tabular_mlp')
    // 既にファイルがある保存先 (保存した後の再確認も既にあると返す)
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation(async (input, init) => {
      const response = await base(input, init)
      if (String(input) === '/api/model/project/target' && response.ok) {
        const body = (await response.json()) as object
        return Response.json({ ...body, exists: true })
      }
      return response
    })
    renderStage({ project: 'aaaaaaaaaaaa' })
    const dialog = await openProjectDialog()
    const saving = await within(dialog).findByRole('group', { name: '保存先' })
    expect(within(saving).getByText(/既にファイルがあります/)).toBeInTheDocument()
    // 上書きは画面の注意で知らせたので, ブラウザの確認ダイアログは出さない (確認は 1 回)
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    await within(dialog).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
    expect(confirm).not.toHaveBeenCalled()
    expect(within(saving).queryByText(/既にファイルがあります/)).toBeNull()
    expect(
      within(saving).getByText('今保存したファイルがあります。もう一度保存すると上書きします。'),
    ).toBeInTheDocument()
  })

  it('学習のプロジェクトに保存した後に変えた定義は, 外すときに下書きに書く', async () => {
    stubApi('/api/model', 'tabular_mlp')
    const first = renderStage({ project: 'aaaaaaaaaaaa' })
    await openAdjust()
    const dialog = await openProjectDialog()
    await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
    const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    expect(screen.getByText('学習のプロジェクトに保存済み')).toBeInTheDocument()
    // 保存した後に定義を変える (入力を足す)
    fireEvent.click(screen.getByRole('button', { name: '入力' }))
    // 保存した後に変えたので, 保存済みの表示は消え, 目印 (*) を出す
    expect(screen.queryByText('学習のプロジェクトに保存済み')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: '保存 *' })).toBeInTheDocument()
    first.unmount()
    // 下書きは変えた後の定義 (加えた入力を持つ)
    expect(Object.keys(onlyDraft().spec.inputs).sort()).toEqual(['input1', 'x'])
    renderStage({ project: 'aaaaaaaaaaaa' })
    expect(
      await screen.findByRole('region', { name: '保存していない定義の下書き' }),
    ).toBeInTheDocument()
  })

  it('学習のプロジェクトに保存してから ML-Studio で問題の設定を替えても, 書いた問題の下書きは残さない', async () => {
    stubApi('/api/model', 'tabular_mlp')
    const first = renderStage({ project: 'aaaaaaaaaaaa' })
    const dialog = await openProjectDialog()
    await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
    const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
    fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
    await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    // 画面の定義は書いた問題のもの. 替えても下書きには書かないことの確認
    switchProject(first, 'bbbbbbbbbbbb')
    await waitFor(() => expect(screen.queryByText('head')).toBeNull())
    expect(
      Object.keys(
        JSON.parse(window.localStorage.getItem('ml-createarchitecture:drafts') ?? '{}') as object,
      ),
    ).toHaveLength(0)
  })

  it('単独では名前とライトモードとダークモードの切り替えを出し, 問題の設定を選ばない', async () => {
    stubApi('/api')
    render(
      <StageApp
        basename=""
        apiBase="/api"
        project={null}
        onProjectChange={() => {}}
        onProjectsChange={() => {}}
        embedded={false}
      />,
    )
    // 単独ではアプリの名前をバーに出し, 見出し (h1) は段階の名前
    expect(await screen.findByText('ML-CreateArchitecture')).toBeInTheDocument()
    expect(
      screen.getByRole('heading', { level: 1, name: 'モデルの作成・選定' }),
    ).toBeInTheDocument()
    const dialog = await openProjectDialog()
    await within(dialog).findByRole('button', { name: /総菜を作る量/ })
    expect(within(dialog).queryByRole('region', { name: '選んだ問題' })).toBeNull()
    expect(within(dialog).getByRole('textbox', { name: '学習のプロジェクトか問題' })).toHaveValue(
      '',
    )
    fireEvent.click(screen.getByRole('button', { name: 'ダークモード' }))
    expect(document.documentElement.classList.contains('dark')).toBe(true)
  })

  describe('保存した後の次の段階', () => {
    /** テンプレートを開いた状態から学習のプロジェクトに保存する (失敗させるなら PUT を 500 にする) */
    async function saveToProject(
      props: Partial<StageAppProps>,
      put?: (accept: boolean, body: { accept_pretrained?: boolean }) => Response | null,
    ) {
      const fetchMock = stubApi('/api/model', 'tabular_mlp')
      if (put) {
        const base = fetchMock.getMockImplementation()!
        fetchMock.mockImplementation(async (input, init) => {
          if (String(input) === '/api/model/project/model' && init?.method === 'PUT') {
            const body = JSON.parse(String(init.body)) as {
              accept_contract: boolean
              accept_pretrained?: boolean
            }
            return put(body.accept_contract, body) ?? base(input, init)
          }
          return base(input, init)
        })
      }
      const view = renderStage({ project: 'aaaaaaaaaaaa', ...props })
      const dialog = await openProjectDialog()
      await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
      const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
      fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
      return { ...view, saving }
    }

    it('nextStage があれば, その段階の名前のボタンを出し, 押すとその鍵で移り, 進みを知らせる', async () => {
      const onStageChange = vi.fn()
      const onProgressChange = vi.fn()
      const { saving } = await saveToProject({
        onStageChange,
        nextStage: 'train',
        onProgressChange,
      })
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      expect(within(saving).getByText(/学習・評価の段階へ進みます/)).toBeInTheDocument()
      expect(onProgressChange).toHaveBeenCalledTimes(1)
      expect(onStageChange).not.toHaveBeenCalled()
      fireEvent.click(within(saving).getByRole('button', { name: '学習・評価の段階へ' }))
      expect(onStageChange).toHaveBeenCalledWith('train')
    })

    it('緑のボタンは次に押す手順の 1 つだけで, 保存の後は次の段階へのボタンになる', async () => {
      // 緑 (主なボタン) の文を並べる
      const greens = (root: HTMLElement) =>
        Array.from(root.querySelectorAll('button.bg-primary-bg')).map((item) => item.textContent)
      stubApi('/api/model', 'tabular_mlp')
      renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn(), nextStage: 'train' })
      const dialog = await openProjectDialog()
      await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
      // テンプレートは開いたので済み, 次は入力と出力を作る
      const template = within(dialog).getByRole('region', { name: '役割に合うテンプレート' })
      expect(within(template).getByText('済み')).toBeInTheDocument()
      const data = within(dialog).getByRole('region', { name: 'データセットから入力と出力を作る' })
      expect(within(data).getByText('次')).toBeInTheDocument()
      expect(greens(dialog)).toEqual(['入力と出力を作る'])
      const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
      expect(within(saving).getByText('未着手')).toBeInTheDocument()
      fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      expect(within(saving).getByText('済み')).toBeInTheDocument()
      expect(greens(dialog)).toEqual(['学習・評価の段階へ'])
    })

    it('入力と出力を作った後にテンプレートを開くと, 入力と出力の手順を「次」に戻し, ボタンも緑にする', async () => {
      const greens = (root: HTMLElement) =>
        Array.from(root.querySelectorAll('button.bg-primary-bg')).map((item) => item.textContent)
      // 記録した定義を開くので, テンプレートは開かずに勧める
      recordedModels = { aaaaaaaaaaaa: RECORDED }
      stubApi('/api/model', 'tabular_mlp', 404, {
        path: '/work/aaaaaaaaaaaa/outputs/dataset',
        inputs: [{ name: 'x', shape: [4, 16], dtype: 'float32', dataset_shape: [null, 16] }],
      })
      vi.spyOn(window, 'confirm').mockReturnValue(true)
      renderStage({ project: 'aaaaaaaaaaaa' })
      await screen.findByText(/この問題に記録した定義を開きました/)
      const dialog = await openProjectDialog()
      const template = await within(dialog).findByRole('region', { name: '役割に合うテンプレート' })
      expect(within(template).getByText('任意')).toBeInTheDocument()
      const data = within(dialog).getByRole('region', { name: 'データセットから入力と出力を作る' })
      await waitFor(() =>
        expect(within(data).getByRole('textbox', { name: 'データセットのフォルダ' })).toHaveValue(
          '/work/aaaaaaaaaaaa/outputs/dataset',
        ),
      )
      fireEvent.click(within(data).getByRole('button', { name: '入力と出力を作る' }))
      await within(data).findByText('済み')
      expect(greens(dialog)).toEqual(['この場所に保存'])
      // テンプレートで定義を置き換えたので, 入力と出力はもう一度作る
      fireEvent.click(
        within(template).getByRole('button', { name: 'テンプレート tabular_mlp を開く' }),
      )
      await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
      expect(within(data).getByText('次')).toBeInTheDocument()
      expect(within(data).queryByText('済み')).toBeNull()
      expect(greens(dialog)).toEqual(['入力と出力を作る'])
    })

    /** 文の入力で, 作り方が学習済みの重みを元に学ぶ問題のデータセットから入力と出力を作る */
    async function applyTextBased(props: Partial<StageAppProps>, label: string, value: string) {
      stubApi('/api/model', null, 404, {
        path: '/work/aaaaaaaaaaaa/outputs/dataset',
        inputs: [
          {
            name: 'tokens',
            shape: [4, 32],
            dtype: 'int64',
            dataset_shape: [null, 32],
            vocabulary: 500,
          },
        ],
        task: 'classification',
        outputs: 2,
        based: { value, label, text_example: 'bert_classifier' },
      })
      renderStage({ project: 'aaaaaaaaaaaa', ...props })
      const dialog = await openProjectDialog()
      const data = within(dialog).getByRole('region', { name: 'データセットから入力と出力を作る' })
      fireEvent.change(within(data).getByRole('textbox', { name: 'データセットのフォルダ' }), {
        target: { value: '/work/aaaaaaaaaaaa/outputs/dataset' },
      })
      fireEvent.click(within(data).getByRole('button', { name: '入力と出力を作る' }))
      await within(data).findByText(new RegExp(`作り方が「${label}」ですが`))
      return data
    }

    it('自前の語彙の文で作り方が学習済みの重みを元に学ぶなら, ML-Studio の下ではデータの分析の段階へのボタンを出す', async () => {
      const onStageChange = vi.fn()
      const data = await applyTextBased({ onStageChange }, '学習済みの特徴の上に頭だけ学習', 'head')
      expect(within(data).queryByText(/lstm_classifier/)).toBeNull()
      expect(within(data).queryByText(/まだ最後まで学習できません/)).toBeNull()
      expect(within(data).queryByRole('button', { name: '問題の設定の段階へ' })).toBeNull()
      fireEvent.click(within(data).getByRole('button', { name: 'データの分析の段階へ' }))
      expect(onStageChange).toHaveBeenCalledWith('data')
    })

    it('単独 (onStageChange が無い) では, 書き出し直す案内だけを出してボタンは出さない', async () => {
      const data = await applyTextBased({}, '全体を微調整', 'finetune')
      expect(
        within(data).getByText(
          '作り方が「全体を微調整」ですが、データセットの文は「語彙の作成とトークン化」で番号にしてあります。学習済みのモデルはこの番号を読めません。データの分析の段階で、文の前処理を「学習済みのモデルの tokenizer でトークン化」に替えて書き出し直してください。書き出し直すと、学習済みのモデルを読むテンプレート bert_classifier を勧めます。',
        ),
      ).toBeInTheDocument()
      expect(within(data).queryByRole('button', { name: 'データの分析の段階へ' })).toBeNull()
    })

    it('nextStage が null ならボタンを出さず, 要る段階が無い文を出す', async () => {
      const { saving } = await saveToProject({ onStageChange: vi.fn(), nextStage: null })
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      expect(within(saving).getByText(/この後に必要な段階はありません/)).toBeInTheDocument()
      expect(within(saving).queryByRole('button', { name: /の段階へ/ })).toBeNull()
    })

    it('nextStage が undefined でもボタンを出さない', async () => {
      const { saving } = await saveToProject({ onStageChange: vi.fn() })
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      expect(
        within(saving).getByText(/学習・評価の段階で、保存した定義を使って/),
      ).toBeInTheDocument()
      expect(within(saving).queryByText(/この後に必要な段階はありません/)).toBeNull()
      expect(within(saving).queryByRole('button', { name: /の段階へ/ })).toBeNull()
    })

    it('単独 (onStageChange が無い) では, 学習・評価の段階を名前で書いた文だけを出す', async () => {
      const { saving } = await saveToProject({ nextStage: 'train' })
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      expect(
        within(saving).getByText(/学習・評価の段階で、保存した定義を使って/),
      ).toBeInTheDocument()
      expect(within(saving).queryByRole('button', { name: /の段階へ/ })).toBeNull()
    })

    it('保存に失敗したら進みを知らせず, ボタンも出さない', async () => {
      const onProgressChange = vi.fn()
      const { saving } = await saveToProject(
        { onStageChange: vi.fn(), nextStage: 'train', onProgressChange },
        () => Response.json({ detail: '書けません' }, { status: 500 }),
      )
      await within(saving).findByText('書けません')
      expect(onProgressChange).not.toHaveBeenCalled()
      expect(within(saving).queryByRole('button', { name: /の段階へ/ })).toBeNull()
    })

    it('「直さずに保存」で書けたら, 進みを知らせてボタンを出す', async () => {
      const onProgressChange = vi.fn()
      const { saving } = await saveToProject(
        { onStageChange: vi.fn(), nextStage: 'train', onProgressChange },
        (accept) =>
          accept
            ? null
            : Response.json(
                {
                  detail: {
                    message: '骨組みに合いません',
                    findings: [{ level: 'error', id: 'x', message: '形が違います' }],
                  },
                },
                { status: 409 },
              ),
      )
      fireEvent.click(await screen.findByRole('button', { name: '直さずに保存' }))
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      expect(onProgressChange).toHaveBeenCalledTimes(1)
      expect(within(saving).getByRole('button', { name: '学習・評価の段階へ' })).toBeInTheDocument()
    })

    it('データセットと形が合わない所では, 作り直す案内と失敗を伝えるボタンを出す', async () => {
      const onProgressChange = vi.fn()
      const { saving } = await saveToProject(
        { onStageChange: vi.fn(), nextStage: 'train', onProgressChange },
        (accept) =>
          accept
            ? null
            : Response.json(
                {
                  detail: {
                    message: '形が合いません',
                    kind: 'dataset',
                    findings: [{ level: 'error', id: 'inputs.x', message: '形が違います.' }],
                  },
                },
                { status: 409 },
              ),
      )
      expect(
        await within(saving).findByRole('heading', { name: 'データセットと形が合わない所' }),
      ).toBeInTheDocument()
      expect(within(saving).getByText(/「入力と出力を作る」で作り直してから/)).toBeInTheDocument()
      // 要点は状態のラベルと 1 文. バックエンドの理由は「詳しく」に畳む
      expect(within(saving).getByText('学習は失敗')).toBeInTheDocument()
      expect(within(saving).getByText('形が合いません').closest('details')).not.toBeNull()
      expect(within(saving).queryByRole('button', { name: '直さずに保存' })).toBeNull()
      fireEvent.click(within(saving).getByRole('button', { name: '失敗すると分かったうえで保存' }))
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      expect(onProgressChange).toHaveBeenCalledTimes(1)
    })

    it('学習済みのモデルがデータセットの前処理と違う所では, そろえる案内とそろえずに保存するボタンを出す', async () => {
      const { saving } = await saveToProject(
        { onStageChange: vi.fn(), nextStage: 'train' },
        (_accept, body) =>
          body.accept_pretrained
            ? null
            : Response.json(
                {
                  detail: {
                    message: '前処理と違う所が 1 件あります。',
                    kind: 'pretrained',
                    findings: [
                      {
                        level: 'error',
                        id: 'nodes.backbone.model_name',
                        message: 'model_name を openai/whisper-tiny にしてください。',
                      },
                    ],
                  },
                },
                { status: 409 },
              ),
      )
      expect(
        await within(saving).findByRole('heading', {
          name: 'データセットの前処理と違う学習済みのモデル',
        }),
      ).toBeInTheDocument()
      expect(within(saving).getByText('予測が悪くなる')).toBeInTheDocument()
      expect(
        within(saving).getByText(
          /学習済みのモデルの名前とリビジョンをデータセットの前処理にそろえます/,
        ),
      ).toBeInTheDocument()
      expect(within(saving).getByText('nodes.backbone.model_name')).toBeInTheDocument()
      expect(
        within(saving).getByText('前処理と違う所が 1 件あります。').closest('details'),
      ).not.toBeNull()
      fireEvent.click(within(saving).getByRole('button', { name: 'そろえずに保存' }))
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
    })

    it('音声の周波数が違う所では, 入力と出力を作り直す案内でなく, 書き出し直す案内を出す', async () => {
      const finding = (id: string) => ({ level: 'error', id, message: `${id} が違います。` })
      const refuse = async (...ids: string[]) => {
        const { saving } = await saveToProject({}, () =>
          Response.json(
            { detail: { message: '違います。', kind: 'pretrained', findings: ids.map(finding) } },
            { status: 409 },
          ),
        )
        const alert = await within(saving).findByRole('alert')
        const text = alert.textContent
        cleanup()
        return text
      }
      const again = /データの分析の段階で、音声の周波数をモデルに合わせて書き出し直してください。/
      const alone = await refuse('nodes.backbone.sampling_rate')
      expect(alone).toMatch(again)
      expect(alone).not.toContain('「入力と出力を作る」を押すと')
      const both = await refuse('nodes.backbone.sampling_rate', 'nodes.backbone.model_name')
      expect(both).toMatch(again)
      expect(both).toContain('「入力と出力を作る」を押すと')
      expect(await refuse('nodes.backbone.model_name')).not.toMatch(again)
      // 前処理が 2 度かかる所も, 入力と出力を作り直しても直らない
      const repeated = /学習済みのモデルの前処理が 2 度かかります。データの分析の段階で/
      const inner = await refuse('subgraphs.encoder.nodes.backbone.inputs')
      expect(inner).toMatch(repeated)
      expect(inner).not.toContain('「入力と出力を作る」を押すと')
      const all = await refuse('nodes.a.inputs', 'nodes.b.sampling_rate', 'nodes.c.revision')
      for (const text of [repeated, again, /「入力と出力を作る」を押すと/])
        expect(all).toMatch(text)
    })

    it('前処理が 2 度かかる所だけなら, 見出しとボタンもそれに合わせる', async () => {
      const refuse = (...ids: string[]) =>
        Response.json(
          {
            detail: {
              message: '2 度かかります。',
              kind: 'pretrained',
              findings: ids.map((id) => ({ level: 'error', id, message: `${id} が重なります。` })),
            },
          },
          { status: 409 },
        )
      const alone = await saveToProject({}, (_accept, body) =>
        body.accept_pretrained ? null : refuse('nodes.backbone.inputs'),
      )
      await within(alone.saving).findByRole('heading', { name: 'データセットの前処理と重なる部品' })
      expect(within(alone.saving).getByText('前処理が 2 度')).toBeInTheDocument()
      fireEvent.click(within(alone.saving).getByRole('button', { name: '直さずに保存' }))
      await within(alone.saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      cleanup()
      const both = await saveToProject({}, () =>
        refuse('nodes.backbone.inputs', 'nodes.other.model_name'),
      )
      await within(both.saving).findByRole('heading', {
        name: 'データセットの前処理と違う学習済みのモデル',
      })
    })

    it('「そろえずに保存」は学習済みのモデルの比べだけを, 「失敗すると分かったうえで保存」は形の確認だけを飛ばす', async () => {
      const sent: [boolean, boolean][] = []
      const refuse = (kind: string) =>
        Response.json(
          {
            detail: {
              message: '合いません',
              kind,
              findings: [{ level: 'error', id: 'x', message: '違います。' }],
            },
          },
          { status: 409 },
        )
      const { saving } = await saveToProject({}, (accept, body) => {
        const pretrained = body.accept_pretrained ?? false
        sent.push([accept, pretrained])
        if (!pretrained) return refuse('pretrained')
        if (!accept) return refuse('dataset')
        return null
      })
      fireEvent.click(await within(saving).findByRole('button', { name: 'そろえずに保存' }))
      fireEvent.click(
        await within(saving).findByRole('button', { name: '失敗すると分かったうえで保存' }),
      )
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      expect(sent).toEqual([
        [false, false],
        [false, true],
        [true, true],
      ])
    })

    it('保存できたときの警告は, 保存した文の下に通知より先に出す', async () => {
      const { saving } = await saveToProject({ onStageChange: vi.fn(), nextStage: 'train' }, () =>
        Response.json({
          path: '/work/aaaaaaaaaaaa/models/model.yaml',
          updated_at: '2026-12-22T00:00:00',
          notes: ['確かめていない大きさがあります。'],
          warnings: ['backbone の revision が main なので、確かめていません。'],
        }),
      )
      const warning = await within(saving).findByText(
        'backbone の revision が main なので、確かめていません。',
      )
      const note = within(saving).getByText('確かめていない大きさがあります。')
      expect(warning.compareDocumentPosition(note) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    })

    it('409 で保存先を確かめ直した場合は, 進みを知らせず, ボタンも出さない', async () => {
      const onProgressChange = vi.fn()
      let first = true
      const { saving } = await saveToProject(
        { onStageChange: vi.fn(), nextStage: 'train', onProgressChange },
        () => {
          if (!first) return new Response(null, { status: 500 })
          first = false
          return Response.json({ detail: '保存先が変わりました' }, { status: 409 })
        },
      )
      await within(saving).findByText(/保存先が変わりました/)
      expect(onProgressChange).not.toHaveBeenCalled()
      expect(within(saving).queryByRole('button', { name: /の段階へ/ })).toBeNull()
    })
  })

  describe('前提が足りない文と戻るボタン', () => {
    const DATA: StageProgress = {
      state: 'blocked',
      summary: 'データセットを書き出していません (データの分析の段階で書き出してください)',
      back: 'data',
    }

    it('データの分析へ戻る文とボタンを出し, 押すとその鍵で移る', async () => {
      const fetchMock = stubApi('/api/model', null, DATA)
      const onStageChange = vi.fn()
      renderStage({ project: 'aaaaaaaaaaaa', onStageChange })
      const note = await screen.findByRole('region', { name: '前提が不足' })
      expect(within(note).getByText(DATA.summary)).toBeInTheDocument()
      expect(
        fetchMock.mock.calls.some(
          ([input]) => String(input) === '/api/model/progress?problem=aaaaaaaaaaaa',
        ),
      ).toBe(true)
      fireEvent.click(within(note).getByRole('button', { name: 'データの分析の段階へ戻る' }))
      expect(onStageChange).toHaveBeenCalledWith('data')
    })

    it('前の問題のモデルの定義を引き継いだかと理由は, 前提が不足の間も出す', async () => {
      const api = stubApi('/api/model', null, DATA)
      const answers = [
        [{ name: '前の月', spec: null, reason: '目的変数が前と違うためです。' }, 200],
        [{ name: '前の月', spec: TEMPLATE, reason: null }, 200],
        [{ detail: '読めません。' }, 422],
        [null, 200],
      ] as const
      const shown = [
        '前の問題「前の月」のモデルの定義は引き継いでいません。目的変数が前と違うためです。',
        '前の問題「前の月」で選んだモデルの定義を引き継ぎます。入力と出力を作るときに開きます。',
        '前の問題のモデルの定義を引き継いだかを確認できません。読めません。',
        null,
      ]
      for (const [index, [body, status]] of answers.entries()) {
        const asked = vi.fn((input: RequestInfo | URL, init?: RequestInit) =>
          String(input) === '/api/model/problems/carried?problem=aaaaaaaaaaaa'
            ? Promise.resolve(new Response(JSON.stringify(body), { status }))
            : api(input, init),
        )
        vi.stubGlobal('fetch', asked)
        const view = renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
        await screen.findByRole('region', { name: '前提が不足' })
        const text = shown[index]!
        if (text !== null) {
          expect(await screen.findByLabelText('前の問題からの引き継ぎ')).toHaveTextContent(text)
        } else {
          await waitFor(() =>
            expect(asked.mock.calls.map(([input]) => String(input))).toContain(
              '/api/model/problems/carried?problem=aaaaaaaaaaaa',
            ),
          )
          expect(screen.queryByLabelText('前の問題からの引き継ぎ')).toBeNull()
        }
        view.unmount()
      }
    })

    it('問題の設定へ戻る場合は問題の設定の鍵で移る', async () => {
      stubApi('/api/model', null, {
        state: 'blocked',
        summary: '仕上がっていません',
        back: 'problem',
      })
      const onStageChange = vi.fn()
      renderStage({ project: 'aaaaaaaaaaaa', onStageChange })
      fireEvent.click(await screen.findByRole('button', { name: '問題の設定の段階へ戻る' }))
      expect(onStageChange).toHaveBeenCalledWith('problem')
    })

    it('問題の設定が完了していなければ, 答える問いを並べ, 戻るボタンで最初の問いの節を開く', async () => {
      stubApi('/api/model', null, {
        state: 'blocked',
        summary: '問題の設定が完了していません。',
        back: 'problem',
        missing: [
          {
            id: 'issue.pain',
            section: 1,
            section_title: '課題',
            title: '何に困っていますか',
            answered: false,
            message: '',
          },
          {
            id: 'ml.group',
            section: 5,
            section_title: '機械学習の役割',
            title: 'まとめる列',
            answered: false,
            message: '',
          },
          {
            id: 'data',
            section: null,
            section_title: null,
            title: null,
            answered: null,
            message: 'データ',
          },
        ],
      })
      const onStageChange = vi.fn()
      renderStage({ project: 'aaaaaaaaaaaa', onStageChange })
      const list = await screen.findByRole('list', { name: '答える問い' })
      expect(
        within(list)
          .getAllByRole('listitem')
          .map((item) => item.textContent),
      ).toEqual(['「1. 課題」の「何に困っていますか」', '「5. 機械学習の役割」の「まとめる列」'])
      fireEvent.click(screen.getByRole('button', { name: '問題の設定の段階へ戻る' }))
      expect(onStageChange).toHaveBeenCalledWith('problem', '/problems/aaaaaaaaaaaa?section=1')
    })

    it('答える問いが 1 つなら, 文に名前があるので並べない', async () => {
      stubApi('/api/model', null, {
        state: 'blocked',
        summary: '問題の設定が完了していません。',
        back: 'problem',
        missing: [
          {
            id: 'issue.pain',
            section: 1,
            section_title: '課題',
            title: '何に困っていますか',
            answered: false,
            message: '',
          },
        ],
      })
      renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
      await screen.findByRole('button', { name: '問題の設定の段階へ戻る' })
      expect(screen.queryByRole('list', { name: '答える問い' })).toBeNull()
    })

    it('知らない鍵ならボタンを出さず文だけを出す', async () => {
      stubApi('/api/model', null, { state: 'blocked', summary: '足りません', back: 'unknown' })
      renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
      expect(await screen.findByText('足りません')).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: /の段階へ戻る/ })).toBeNull()
    })

    it('単独 (onStageChange が無い) では文だけを出す', async () => {
      stubApi('/api/model', null, DATA)
      renderStage({ project: 'aaaaaaaaaaaa' })
      expect(await screen.findByText(DATA.summary)).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: /の段階へ戻る/ })).toBeNull()
    })

    it('skip では前提の文を出さず, 定義が要らないことだけを出す', async () => {
      stubApi('/api/model', null, {
        state: 'skip',
        summary: 'この問題ではモデルの定義は必要ありません',
        back: null,
      })
      renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
      expect(
        await screen.findByText('この問題ではモデルの定義は必要ありません'),
      ).toBeInTheDocument()
      expect(screen.queryByRole('region', { name: '前提が不足' })).toBeNull()
    })

    /** 進みの応答が全て返り, 画面に反映されるまで待つ */
    async function progressSettled(fetchMock: ReturnType<typeof stubApi>) {
      const calls = () =>
        fetchMock.mock.calls
          .map(([input], index) => [String(input), index] as const)
          .filter(([url]) => url.includes('/progress?'))
      await waitFor(() => expect(calls().length).toBeGreaterThan(0))
      await Promise.all(calls().map(([, index]) => fetchMock.mock.results[index]!.value))
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0))
      })
    }

    it('stale と none では何も出さない', async () => {
      for (const state of ['stale', 'none'] as const) {
        const fetchMock = stubApi('/api/model', null, { state, summary: '古い', back: 'data' })
        const view = renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
        await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
        await progressSettled(fetchMock)
        expect(screen.queryByText('古い')).toBeNull()
        expect(screen.queryByRole('button', { name: /の段階へ戻る/ })).toBeNull()
        view.unmount()
      }
    })

    it('進みを読めない (404, 422) ときと問題を選んでいないときは何も出さず, 読みもしない', async () => {
      for (const status of [404, 422]) {
        const fetchMock = stubApi('/api/model', null, status)
        const view = renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
        await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
        await progressSettled(fetchMock)
        expect(screen.queryByRole('region', { name: '前提が不足' })).toBeNull()
        view.unmount()
      }
      const fetchMock = stubApi('/api/model', null, DATA)
      renderStage({ onStageChange: vi.fn() })
      await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
      expect(screen.queryByRole('region', { name: '前提が不足' })).toBeNull()
      expect(fetchMock.mock.calls.some(([input]) => String(input).includes('/progress'))).toBe(
        false,
      )
    })

    /** 組み直して保存し直す進み (① の頭に次の操作の説明を出す. ダイアログは自動で開かない) */
    const RECOMPOSE: StageProgress = {
      state: 'stale',
      summary: '古い',
      back: null,
      next: { label: 'この場所に保存', detail: '部品を組み直したら保存し直します。', path: null },
    }

    it('前提が不足のときは ② と ③ を出さず, 始め方のボタンも出さない', async () => {
      stubApi('/api/model', null, DATA)
      renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
      const decide = await screen.findByRole('region', { name: '決めること' })
      expect(await within(decide).findByRole('region', { name: '前提が不足' })).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: /^調整する/ })).toBeNull()
      expect(screen.queryByRole('button', { name: /^詳しく見る/ })).toBeNull()
      expect(screen.queryByRole('button', { name: 'データセットと学習のプロジェクト' })).toBeNull()
    })

    it('読み直しが失敗したら古い文を消す', async () => {
      const fetchMock = stubApi('/api/model', 'tabular_mlp', RECOMPOSE)
      const base = fetchMock.getMockImplementation()!
      let failing = false
      fetchMock.mockImplementation(async (input, init) =>
        failing && String(input).includes('/progress?')
          ? new Response(JSON.stringify({ detail: '読めません' }), { status: 422 })
          : base(input, init),
      )
      renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
      expect(await screen.findByText(RECOMPOSE.next!.detail)).toBeInTheDocument()
      const dialog = await openProjectDialog()
      await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
      failing = true
      const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
      fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      await waitFor(() => expect(screen.queryByText(RECOMPOSE.next!.detail)).toBeNull())
    })

    it('学習のプロジェクトに保存すると進みを読み直す', async () => {
      const fetchMock = stubApi('/api/model', 'tabular_mlp', RECOMPOSE)
      renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
      const dialog = await openProjectDialog()
      await within(dialog).findByText(/テンプレート tabular_mlp を開きました/)
      const count = () =>
        fetchMock.mock.calls.filter(([input]) => String(input).includes('/progress?')).length
      await waitFor(() => expect(count()).toBe(1))
      const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
      fireEvent.click(within(saving).getByRole('button', { name: 'この場所に保存' }))
      await within(saving).findByText('/work/aaaaaaaaaaaa/models/model.yaml に保存しました。')
      await waitFor(() => expect(count()).toBe(2))
    })
  })
})

describe('進捗の次の操作がダイアログのときに自動で開く', () => {
  const BUILD: StageProgress = {
    state: 'none',
    summary: 'モデルの定義をまだ保存していません',
    back: null,
    next: {
      label: '入力と出力を作る',
      detail: '入力と出力を作ったら、「この場所に保存」で学習のプロジェクトに保存します。',
      path: '/?dialog=project',
    },
  }
  const findDialog = () =>
    screen.findByRole('dialog', { name: 'データセットと学習のプロジェクト', hidden: true })
  const queryDialog = () =>
    screen.queryByRole('dialog', { name: 'データセットと学習のプロジェクト', hidden: true })

  it('自動で開き, 選んだ問題のデータセットと保存先を入れる', async () => {
    const fetchMock = stubApi('/api/model', null, BUILD)
    renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
    const dialog = await findDialog()
    await waitFor(() =>
      expect(within(dialog).getByRole('textbox', { name: 'データセットのフォルダ' })).toHaveValue(
        '/work/aaaaaaaaaaaa/outputs/dataset',
      ),
    )
    // 保存先の本文は短い形で, 全体のパスはたたんだ「場所」の中に出す
    const target = await within(dialog).findByRole('group', { name: '保存先' })
    expect(within(target).getByText('保存先: 学習のプロジェクトの models/model.yaml')).toBeVisible()
    const place = within(target).getByText('/work/aaaaaaaaaaaa/models/model.yaml')
    expect(place).not.toBeVisible()
    fireEvent.click(within(target).getByText('場所'))
    expect(place).toBeVisible()
    // 保存先の確認は 1 回だけ (「保存先を確認する」を自動で済む)
    expect(
      fetchMock.mock.calls.filter(([input]) => String(input) === '/api/model/project/target'),
    ).toHaveLength(1)
  })

  it('閉じた後は, 進捗を読み直しても開き直さない', async () => {
    stubApi('/api/model', null, BUILD)
    const { rerender } = renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
    const dialog = await findDialog()
    fireEvent.click(within(dialog).getByRole('button', { name: '閉じる' }))
    await waitFor(() => expect(queryDialog()).toBeNull())
    rerender(
      <StageApp
        basename="/model"
        apiBase="/api/model"
        project="aaaaaaaaaaaa"
        onProjectChange={vi.fn()}
        onProjectsChange={vi.fn()}
        embedded
        onStageChange={vi.fn()}
      />,
    )
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(queryDialog()).toBeNull()
  })

  it('ML-Studio で段階を開き直す (部品を作り直す) と, 保存するまでは再び開く', async () => {
    stubApi('/api/model', null, BUILD)
    const first = renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
    fireEvent.click(within(await findDialog()).getByRole('button', { name: '閉じる' }))
    await waitFor(() => expect(queryDialog()).toBeNull())
    first.unmount()
    renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
    expect(await findDialog()).toBeInTheDocument()
  })

  it('次の操作が無いか, ダイアログを指さない進捗と, 単独では開かない', async () => {
    for (const progress of [
      { state: 'done', summary: '保存しています', back: null, next: null },
      { ...BUILD, next: { ...BUILD.next!, label: 'この場所に保存', path: null } },
    ] satisfies StageProgress[]) {
      const fetchMock = stubApi('/api/model', null, progress)
      const view = renderStage({ project: 'aaaaaaaaaaaa', onStageChange: vi.fn() })
      await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
      await waitFor(() =>
        expect(fetchMock.mock.calls.some(([input]) => String(input).includes('/progress?'))).toBe(
          true,
        ),
      )
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0))
      })
      expect(queryDialog()).toBeNull()
      view.unmount()
    }
    const fetchMock = stubApi('/api/model', null, BUILD)
    renderStage()
    await screen.findByRole('button', { name: 'データセットと学習のプロジェクト' })
    expect(fetchMock.mock.calls.some(([input]) => String(input).includes('/progress?'))).toBe(false)
    expect(queryDialog()).toBeNull()
  })
})

describe('何も作っていないキャンバス', () => {
  it('部品や出力が無いことをエラーにせず, 始め方を案内する', async () => {
    const fetchMock = stubApi()
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      const path = String(input).slice('/api/model'.length)
      if (path === '/units') return Response.json([])
      if (path === '/check') {
        return Response.json({
          ...CHECKED,
          ok: false,
          issues: [
            {
              severity: 'error',
              code: 'no_nodes',
              message: 'nodes',
              node: null,
              location: 'nodes',
            },
            {
              severity: 'error',
              code: 'no_outputs',
              message: 'outputs',
              node: null,
              location: 'outputs',
            },
            {
              severity: 'warning',
              code: 'unused_input',
              message: '入力 x は使われていません',
              node: null,
              location: 'inputs.x',
            },
          ],
        })
      }
      if (path === '/models' || path === '/examples') return Response.json([])
      return new Response(null, { status: 404 })
    })
    renderStage()
    // 始め方は ① 決める欄の頭に出し, ② と ③ はたたんで始める
    const decide = await screen.findByRole('region', { name: '決めること' })
    expect(within(decide).getByText(/で入力と出力を作るか/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^調整する/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
    expect(screen.getByRole('button', { name: /^詳しく見る/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
    await openAdjust()
    expect(await screen.findByText(/まだ部品がありません/)).toBeInTheDocument()
    await waitFor(() =>
      expect(fetchMock.mock.calls.some(([input]) => String(input).endsWith('/check'))).toBe(true),
    )
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 600))
    })
    expect(screen.queryByText('部品を 1 つ以上置いてください')).toBeNull()
    expect(screen.queryByText(/出力を 1 つ以上足してください/)).toBeNull()
    expect(screen.queryByText('入力 x は使われていません')).toBeNull()
    expect(screen.queryByRole('note', { name: '使われていない入力' })).toBeNull()
  })
})

describe('3 つの欄', () => {
  /** 記録した定義を開き, ノード head にエラーと注意がある確認の結果を返す */
  function stubWithIssues() {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    const fetchMock = stubApi('/api/model')
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation(async (input, init) =>
      String(input).endsWith('/check')
        ? Response.json({
            ...CHECKED,
            ok: false,
            params: 34,
            issues: [
              {
                severity: 'error',
                code: 'missing_param',
                message: '引数 out_features がありません',
                node: 'head',
                location: 'params.out_features',
              },
              {
                severity: 'warning',
                code: 'unused_input',
                message: '入力 y は使われていません',
                node: null,
                location: 'inputs.y',
              },
            ],
          })
        : base(input, init),
    )
  }

  it('① の直すところのノードを押すと, ② を開いてそのノードを選ぶ', async () => {
    stubWithIssues()
    renderStage({ project: 'aaaaaaaaaaaa' })
    const decide = await screen.findByRole('region', { name: '決めること' })
    const fixes = await within(decide).findByRole('region', { name: '直すところ' })
    expect(within(fixes).getByText('引数 out_features がありません')).toBeInTheDocument()
    // 注意は ① に出さない
    expect(within(decide).queryByText('入力 y は使われていません')).toBeNull()
    const adjust = screen.getByRole('button', { name: /^調整する/ })
    expect(adjust).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(within(fixes).getByRole('button', { name: /^head/ }))
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /^調整する/ })).toHaveAttribute(
        'aria-expanded',
        'true',
      ),
    )
    // 詳細の欄が開き, 選んだノードの名前の欄が出る
    const detail = await screen.findByRole('complementary', { name: '詳細' })
    expect(await within(detail).findByDisplayValue('head')).toBeInTheDocument()
  })

  it('③ に形の推定の結果と注意を出し, YAML を見るボタンを置く', async () => {
    stubWithIssues()
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByRole('region', { name: '直すところ' })
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    expect(await screen.findByText('入力 y は使われていません')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'YAML を見る' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Python のコードを見る' })).toBeInTheDocument()
  })

  it('直すところがある間は, ① の頭に直してから保存することを出す', async () => {
    stubWithIssues()
    renderStage({ project: 'aaaaaaaaaaaa' })
    const decide = await screen.findByRole('region', { name: '決めること' })
    expect(
      await within(decide).findByText(
        /「直すところ」を直してから、.*「この場所に保存」で保存します。/,
      ),
    ).toBeInTheDocument()
  })

  it('② を開いてからたたんでも, ① の直すところを押すと開き直す', async () => {
    stubWithIssues()
    renderStage({ project: 'aaaaaaaaaaaa' })
    const fixes = await screen.findByRole('region', { name: '直すところ' })
    await openAdjust()
    fireEvent.click(screen.getByRole('button', { name: /^調整する/ }))
    expect(screen.getByRole('button', { name: /^調整する/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
    fireEvent.click(within(fixes).getByRole('button', { name: /^head/ }))
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /^調整する/ })).toHaveAttribute(
        'aria-expanded',
        'true',
      ),
    )
    const detail = await screen.findByRole('complementary', { name: '詳細' })
    expect(await within(detail).findByDisplayValue('head')).toBeInTheDocument()
  })

  it('② を開いている間に ① の直すところを押しても, ② を作り直さず検索の文字が残る', async () => {
    stubWithIssues()
    renderStage({ project: 'aaaaaaaaaaaa' })
    const fixes = await screen.findByRole('region', { name: '直すところ' })
    await openAdjust()
    const search = screen.getByPlaceholderText(/^部品を探す/)
    fireEvent.change(search, { target: { value: 'Linear' } })
    fireEvent.click(within(fixes).getByRole('button', { name: /^head/ }))
    const detail = await screen.findByRole('complementary', { name: '詳細' })
    expect(await within(detail).findByDisplayValue('head')).toBeInTheDocument()
    expect(screen.getByPlaceholderText(/^部品を探す/)).toBe(search)
    expect(search).toHaveValue('Linear')
  })

  it('② と ③ の中には主なボタン (primary) を置かない', async () => {
    stubWithIssues()
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByRole('region', { name: '直すところ' })
    await openAdjust()
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    await screen.findByRole('button', { name: 'YAML を見る' })
    for (const title of [/^調整する/, /^詳しく見る/]) {
      const section = screen.getByRole('button', { name: title }).closest('section')!
      expect(section.querySelector('.bg-primary-bg')).toBeNull()
    }
  })

  it('一度も ② を開いていない間の Ctrl+S は, 保存せずに押す所を案内する', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    const fetchMock = stubApi('/api/model')
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByText(/この問題に記録した定義を開きました/)
    fireEvent.keyDown(screen.getByRole('region', { name: '決めること' }), {
      key: 's',
      ctrlKey: true,
    })
    expect(
      await screen.findByText('保存するときは、「調整する」を開き、上の「保存」を押します。'),
    ).toBeInTheDocument()
    expect(
      fetchMock.mock.calls.some(([, init]) => (init as RequestInit | undefined)?.method === 'PUT'),
    ).toBe(false)
  })

  it('Ctrl+S の案内は, ② を見出しから開くと消える', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    stubApi('/api/model')
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByText(/この問題に記録した定義を開きました/)
    const decide = screen.getByRole('region', { name: '決めること' })
    fireEvent.keyDown(decide, { key: 's', ctrlKey: true })
    const hint = '保存するときは、「調整する」を開き、上の「保存」を押します。'
    expect(await screen.findByText(hint)).toBeInTheDocument()
    await openAdjust()
    await screen.findByRole('button', { name: /^調整する/, expanded: true })
    expect(screen.queryByText(hint)).toBeNull()
    // たたんでも, 案内は出し直さない
    fireEvent.click(screen.getByRole('button', { name: /^調整する/ }))
    expect(screen.queryByText(hint)).toBeNull()
  })

  it('Ctrl+S の案内は, ③ の見出しを押しても残る', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    stubApi('/api/model')
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByText(/この問題に記録した定義を開きました/)
    const decide = screen.getByRole('region', { name: '決めること' })
    fireEvent.keyDown(decide, { key: 's', ctrlKey: true })
    const hint = '保存するときは、「調整する」を開き、上の「保存」を押します。'
    expect(await screen.findByText(hint)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    await screen.findByRole('button', { name: /^詳しく見る/, expanded: true })
    expect(screen.getByText(hint)).toBeInTheDocument()
  })

  it('Ctrl+S の案内は, ② を閉じるときには消さない', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    stubApi('/api/model')
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByText(/この問題に記録した定義を開きました/)
    await openAdjust()
    const adjust = await screen.findByRole('button', { name: /^調整する/, expanded: true })
    // ② を開いた後は保存のボタンがあり, Ctrl+S は保存する. ② を開いたまま案内が出ている所を
    // 作るため, 保存のボタンの目印を外してから押す
    await waitFor(() => expect(document.querySelector('[data-save]')).not.toBeNull())
    document.querySelector('[data-save]')!.removeAttribute('data-save')
    const decide = screen.getByRole('region', { name: '決めること' })
    fireEvent.keyDown(decide, { key: 's', ctrlKey: true })
    const hint = '保存するときは、「調整する」を開き、上の「保存」を押します。'
    expect(await screen.findByText(hint)).toBeInTheDocument()
    fireEvent.click(adjust)
    await screen.findByRole('button', { name: /^調整する/, expanded: false })
    expect(screen.getByText(hint)).toBeInTheDocument()
  })

  it('Ctrl+S の案内は, / で ② を開いても消える', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    stubApi('/api/model')
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByText(/この問題に記録した定義を開きました/)
    const decide = screen.getByRole('region', { name: '決めること' })
    fireEvent.keyDown(decide, { key: 's', ctrlKey: true })
    const hint = '保存するときは、「調整する」を開き、上の「保存」を押します。'
    expect(await screen.findByText(hint)).toBeInTheDocument()
    fireEvent.keyDown(decide, { key: '/' })
    await screen.findByRole('button', { name: /^調整する/, expanded: true })
    expect(screen.queryByText(hint)).toBeNull()
  })

  it('② を開いても, Ctrl+S の案内でない通知は消さない', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    stubApi('/api/model')
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByText(/この問題に記録した定義を開きました/)
    await openAdjust()
    await screen.findByRole('button', { name: /^調整する/, expanded: true })
    expect(screen.getByText(/この問題に記録した定義を開きました/)).toBeInTheDocument()
  })

  it('本体のノードのライセンスの行を押すと, 部分モデルに同じ名前があっても本体で選ぶ', async () => {
    const port = { description: '', optional: false, variadic: false }
    const unit = {
      name: 'hf.Enc',
      category: 'hf',
      source: '',
      description: '',
      params: [
        {
          name: 'name',
          kind: 'str',
          default: null,
          required: true,
          description: '',
          minimum: null,
          maximum: null,
          choices: null,
        },
      ],
      inputs: [{ name: 'input', ...port }],
      outputs: [{ name: 'out', ...port }],
      forward_params: [],
      extra_params: false,
      available: true,
      reason: '',
      weights_params: ['name'],
    }
    recordedModels = {
      aaaaaaaaaaaa: {
        format_version: 1,
        name: 'licensed',
        inputs: { x: { shape: [4, 16], ui: { x: 40, y: 160 } } },
        nodes: {
          enc: { unit: 'hf.Enc', params: { name: 'body-model' }, inputs: 'x' },
          blk1: { unit: 'sub.blk', inputs: 'enc' },
        },
        outputs: { y: 'blk1' },
        subgraphs: {
          blk: {
            inputs: { h: { shape: [4, 16] } },
            nodes: { enc: { unit: 'hf.Enc', params: { name: 'sub-model' }, inputs: 'h' } },
            outputs: { o: 'enc' },
          },
        },
      },
    }
    const fetchMock = stubApi('/api/model')
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input)
      if (url.endsWith('/units')) return Response.json([unit])
      if (url.endsWith('/pretrained')) {
        const { params } = JSON.parse(String(init?.body)) as { params: { name: string } }
        return Response.json({
          unit: 'hf.Enc',
          library: 'transformers',
          model: params.name,
          licenses: [],
          confirmed: false,
          status: 'unknown',
          redistributable: false,
          gated: false,
          alert: true,
          message: `${params.name} のライセンスを確認してください。`,
        })
      }
      return base(input, init)
    })
    renderStage({ project: 'aaaaaaaaaaaa' })
    const licenses = await screen.findByRole('region', { name: '確認が要るライセンス' })
    // 部分モデルの中のノードを選んで部分モデルを開いた後に, 本体のノードの行を押す
    fireEvent.click(await within(licenses).findByRole('button', { name: /^sub\.blk の enc/ }))
    const detail = await screen.findByRole('complementary', { name: '詳細' })
    expect(await within(detail).findByDisplayValue('sub-model')).toBeInTheDocument()
    fireEvent.click(within(licenses).getByRole('button', { name: /^enc/ }))
    expect(await within(detail).findByDisplayValue('body-model')).toBeInTheDocument()
  })

  it('② のたたんだ行に, 始めた定義から変えた項目の数を出す', async () => {
    recordedModels = { aaaaaaaaaaaa: RECORDED }
    stubApi('/api/model')
    renderStage({ project: 'aaaaaaaaaaaa' })
    await screen.findByText(/この問題に記録した定義を開きました/)
    expect(screen.getByRole('button', { name: /^調整する/ })).toHaveTextContent('既定のまま')
    await openAdjust()
    fireEvent.click(screen.getByRole('button', { name: '入力' }))
    expect(screen.getByRole('button', { name: /^調整する/ })).toHaveTextContent('1 項目を変えた')
  })
})

describe('使っていない入力', () => {
  type Graph = { inputs: object; nodes: Record<string, { inputs?: unknown }>; outputs: object }
  const NOTE = { name: '使われていない入力' }
  const PICK = { name: 'pitch をキャンバスで選ぶ' }
  const MESSAGE = /入力 pitch は使われていません。/

  /** 入力 x と pitch があり, x だけを head につないだ定義 */
  const HALF = {
    ...RECORDED,
    inputs: { ...RECORDED.inputs, pitch: { shape: [4, 1], ui: { x: 40, y: 300 } } },
  }
  /** 2 つの入力を並べて head につないだ定義 */
  const JOINED = {
    ...HALF,
    nodes: {
      join: { unit: 'op.Concat', inputs: { xs: ['x', 'pitch'] } },
      head: { ...RECORDED.nodes.head, inputs: 'join' },
    },
  }
  /** 使っている部分モデル blk の中に, 使っていない入力 mask がある定義 */
  const NESTED = {
    ...HALF,
    nodes: { head: { unit: 'sub.blk', inputs: { h: 'x', mask: 'pitch' } } },
    subgraphs: {
      blk: {
        inputs: { h: { shape: [4, 16] }, mask: { shape: [4, 1] } },
        nodes: { fc: { unit: 'nn.Linear', inputs: 'h' } },
        outputs: { o: 'fc' },
      },
    },
  }

  /** どこにもつないでいない入力の注意 (確認の API と同じ形) */
  function unusedOf({ inputs, nodes, outputs }: Graph, sub: string | null = null) {
    const used = JSON.stringify([Object.values(nodes).map((node) => node.inputs), outputs])
    return Object.keys(inputs)
      .filter((name) => !used.includes(`"${name}"`))
      .map((name) => ({
        severity: 'warning',
        code: 'unused_input',
        message: `${sub === null ? '' : `部分モデル ${sub}: `}入力 ${name} は使われていません。`,
        node: null,
        location: `${sub === null ? '' : `subgraphs.${sub}.`}inputs.${name}`,
        subgraph: sub,
      }))
  }

  /** 送った定義の使っていない入力を答える API を置き, 定義を記録した問題を開く */
  async function openRecorded(spec: object, props: Partial<StageAppProps> = {}) {
    recordedModels = { aaaaaaaaaaaa: spec }
    const fetchMock = stubApi('/api/model')
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation(async (input, init) => {
      if (!String(input).endsWith('/check')) return base(input, init)
      const { spec: sent } = JSON.parse(String(init?.body)) as {
        spec: Graph & { subgraphs?: Record<string, Graph> }
      }
      const inner = Object.entries(sent.subgraphs ?? {})
      return Response.json({
        ...CHECKED,
        issues: [...unusedOf(sent), ...inner.flatMap(([name, graph]) => unusedOf(graph, name))],
      })
    })
    const view = renderStage({ project: 'aaaaaaaaaaaa', ...props })
    await screen.findByText(/この問題に記録した定義を開きました/)
    return { ...view, fetchMock }
  }

  /** 今の定義の確認の結果が画面に届くまで待つ (出ないことを確かめる前に) */
  async function checked() {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 700))
    })
    // 部分モデルの編集中は, 本体の形を受け取ってからもう一度確かめる
    await waitFor(() => expect(screen.queryByText('確認しています…')).toBeNull(), { timeout: 3000 })
  }

  it('1 つだけをつないだ定義では, たたまない ① に出し, ② と ③ には重ねない', async () => {
    await openRecorded(HALF)
    const decide = screen.getByRole('region', { name: '決めること' })
    const note = await within(decide).findByRole('note', NOTE)
    expect(note).toHaveTextContent('このまま学習すると、pitch の値は予測に使われません。')
    // ② (何も選んでいないときの詳細) と ③ を開いても, 同じ文は 1 つだけ
    await openAdjust()
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    await screen.findByRole('button', { name: 'YAML を見る' })
    await checked()
    expect(screen.getAllByText(MESSAGE)).toHaveLength(1)
    // ① に出した注意があるので, ③ に「注意はありません」と書かない
    expect(screen.queryByText('注意はありません。')).toBeNull()
  })

  it('両方をつないだ定義では出さない', async () => {
    await openRecorded(JOINED)
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    expect(await screen.findByText('注意はありません。')).toBeInTheDocument()
    await checked()
    expect(screen.queryByRole('note', NOTE)).toBeNull()
  })

  it('別の定義を開いたら, 次の確認を待たずに前の定義の注意を消す', async () => {
    const view = await openRecorded(HALF)
    await screen.findByRole('note', NOTE)
    recordedModels = { ...recordedModels, bbbbbbbbbbbb: { ...JOINED, name: 'joined' } }
    // 開いた後の確認は答えない
    const base = view.fetchMock.getMockImplementation()!
    view.fetchMock.mockImplementation((input, init) =>
      String(input).endsWith('/check') ? new Promise(() => undefined) : base(input, init),
    )
    await openAdjust()
    switchProject(view, 'bbbbbbbbbbbb')
    await waitFor(() =>
      expect(document.querySelector('.react-flow__node[data-id="join"]')).not.toBeNull(),
    )
    expect(screen.queryByRole('note', NOTE)).toBeNull()
  })

  it('出力の無い定義では ① に出さず, ③ の注意は残す', async () => {
    await openRecorded({ ...HALF, outputs: {} })
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    expect(await screen.findByText(MESSAGE)).toBeInTheDocument()
    await checked()
    expect(screen.queryByRole('note', NOTE)).toBeNull()
  })

  it('保存するダイアログを開いている間はその中にだけ出し, 保存と次の段階へは止めない', async () => {
    const onStageChange = vi.fn()
    await openRecorded(HALF, { onStageChange, nextStage: 'train' })
    await screen.findByRole('note', NOTE)
    const dialog = await openProjectDialog()
    const saving = within(dialog).getByRole('region', { name: '学習のプロジェクトに保存' })
    const note = within(saving).getByRole('note', NOTE)
    expect(screen.getAllByRole('note', NOTE)).toEqual([note])
    const save = within(saving).getByRole('button', { name: 'この場所に保存' })
    await waitFor(() => expect(save).toBeEnabled())
    fireEvent.click(save)
    const onward = await within(saving).findByRole('button', { name: '学習・評価の段階へ' })
    // 保存のボタンの後, 次の段階へのボタンの前に出す
    expect(save.compareDocumentPosition(note)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    expect(note.compareDocumentPosition(onward)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    expect(within(note).getByRole('button', PICK)).toBeEnabled()
    fireEvent.click(onward)
    expect(onStageChange).toHaveBeenCalledWith('train')
  })

  it('保存している間は, ダイアログの入力を選ぶ操作を止める', async () => {
    const { fetchMock } = await openRecorded(HALF)
    const base = fetchMock.getMockImplementation()!
    let finish = () => undefined as void
    const gate = new Promise<void>((resolve) => (finish = resolve))
    fetchMock.mockImplementation(async (input, init) => {
      if (init?.method === 'PUT') await gate
      return base(input, init)
    })
    await screen.findByRole('note', NOTE)
    const dialog = await openProjectDialog()
    const save = within(dialog).getByRole('button', { name: 'この場所に保存' })
    await waitFor(() => expect(save).toBeEnabled())
    fireEvent.click(save)
    const pick = within(dialog).getByRole('button', PICK)
    await waitFor(() => expect(pick).toBeDisabled())
    finish()
    await waitFor(() => expect(pick).toBeEnabled())
  })

  it('ダイアログの入力を選ぶ操作は, ダイアログを閉じて ② を開き, キャンバスでその入力を選ぶ', async () => {
    await openRecorded(HALF)
    await screen.findByRole('note', NOTE)
    const dialog = await openProjectDialog()
    fireEvent.click(within(dialog).getByRole('button', PICK))
    await waitFor(() =>
      expect(document.querySelector('.react-flow__node[data-id="pitch"]')?.classList).toContain(
        'selected',
      ),
    )
    expect(
      screen.queryByRole('dialog', { name: 'データセットと学習のプロジェクト', hidden: true }),
    ).toBeNull()
    await waitFor(() => expect(document.activeElement).toBe(document.getElementById('canvas')))
    // ダイアログを閉じたので, ① に出す
    const decide = screen.getByRole('region', { name: '決めること' })
    expect(within(decide).getByRole('note', NOTE)).toBeInTheDocument()
  })

  it('左右の欄を重ねて出す幅では, 入力を選ぶときに欄を畳んでキャンバスを隠さない', async () => {
    const width = vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(360)
    try {
      await openRecorded(HALF)
      const note = await screen.findByRole('note', NOTE)
      await openAdjust()
      fireEvent.click(await screen.findByRole('button', { name: '詳細を開く' }))
      expect(screen.getByRole('complementary', { name: '詳細' })).toBeInTheDocument()
      fireEvent.click(within(note).getByRole('button', PICK))
      await waitFor(() => expect(screen.queryByRole('complementary', { name: '詳細' })).toBeNull())
      expect(document.querySelector('.react-flow__node[data-id="pitch"]')?.classList).toContain(
        'selected',
      )
    } finally {
      width.mockRestore()
    }
  })

  it('部分モデルを編集している間も本体の入力を知らせ, 選ぶと本体に戻る', async () => {
    await openRecorded({
      ...HALF,
      nodes: { head: { unit: 'sub.blk', inputs: { h: 'x' } } },
      subgraphs: { blk: { ...NESTED.subgraphs.blk, inputs: { h: { shape: [4, 16] } } } },
    })
    const note = await screen.findByRole('note', NOTE)
    await openAdjust()
    fireEvent.doubleClick(
      await waitFor(() => {
        const node = document.querySelector('.react-flow__node[data-id="head"]')
        expect(node).not.toBeNull()
        return node!
      }),
    )
    await waitFor(() =>
      expect(document.querySelector('.react-flow__node[data-id="fc"]')).not.toBeNull(),
    )
    await checked()
    expect(note).toBeInTheDocument()
    // 部分モデルに入力を足した後も, 本体から確かめる
    fireEvent.click(screen.getByRole('button', { name: '入力' }))
    await within(note).findByRole('button', { name: 'sub.blk の input1 をキャンバスで選ぶ' })
    fireEvent.click(within(note).getByRole('button', PICK))
    await waitFor(() =>
      expect(document.querySelector('.react-flow__node[data-id="pitch"]')?.classList).toContain(
        'selected',
      ),
    )
  })

  it('使っている部分モデルの中の入力は, 部分モデルの名前を添えて知らせ, 選ぶとその中を開く', async () => {
    await openRecorded(NESTED)
    const note = await screen.findByRole('note', NOTE)
    expect(note).toHaveTextContent('部分モデル blk: 入力 mask は使われていません。')
    fireEvent.click(
      within(note).getByRole('button', { name: 'sub.blk の mask をキャンバスで選ぶ' }),
    )
    await waitFor(() =>
      expect(document.querySelector('.react-flow__node[data-id="mask"]')?.classList).toContain(
        'selected',
      ),
    )
    // 部分モデルだけを確かめた結果の同じ注意も, ③ に重ねない
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    await screen.findByRole('button', { name: 'YAML を見る' })
    await checked()
    expect(screen.getAllByText(/入力 mask は使われていません。/)).toHaveLength(1)
  })
})
