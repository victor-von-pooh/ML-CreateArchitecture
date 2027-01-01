// モデルの定義 (ML-ModelControl の YAML と同じ形) と, キャンバスのノードと線の変換

/** 部品の引数の定義 (ML-ModelControl の ParamSpec) */
export interface ParamSpec {
  name: string
  kind: string
  default: unknown
  required: boolean
  description: string
  minimum: number | null
  maximum: number | null
  choices: unknown[] | null
  /** 値の候補 (候補以外も書ける. モデルの名前など) */
  suggestions?: unknown[] | null
  /** 種類が任意の引数の, 受け取れる値の種類 (int, bool, null など) */
  types?: string[] | null
}

/** 部品のポートの定義 (ML-ModelControl の PortSpec) */
export interface PortSpec {
  name: string
  description: string
  optional: boolean
  variadic: boolean
}

/** 部品の定義 (ML-ModelControl の describe_units の 1 件) */
export interface UnitSpec {
  name: string
  category: string
  source: string
  description: string
  params: ParamSpec[]
  inputs: PortSpec[]
  outputs: PortSpec[]
  forward_params: ParamSpec[]
  extra_params: boolean
  available: boolean
  reason: string
  /** 学習済みの重みを読む引数の名前 (空なら重みを読まない部品. ライセンスの欄を出すもの) */
  weights_params?: string[]
  /** 起動の設定のモジュールから読み込んだ自作の部品の, 宣言したモジュール (他は空) */
  module?: string
}

/** 位置などの画面の情報 */
export interface Ui {
  x?: number
  y?: number
  [key: string]: unknown
}

export interface InputDef {
  shape?: number[]
  dtype?: string
  fill?: string
  description?: string
  ui?: Ui
}

/** キーの付け替えの 1 行 (前置きの置き換えか, 番号を付け替える正規表現) */
export interface RemapRule {
  from?: string
  pattern?: string
  to: string
  offset?: number
}

/** 外部の重み (ファイル, Hugging Face の保存場所, 学習済みの部品のどれか 1 つから読む) */
export interface WeightsDef {
  path?: string
  hub?: string
  file?: string
  revision?: string
  unit?: string
  params?: Record<string, unknown>
  state_key?: string
  remap?: RemapRule[]
  strict?: boolean
  /** path の重みのライセンス (使う人が配布元で確認して書く識別子. 複数はカンマで区切る) */
  license?: string
}

export interface NodeDef {
  unit: string
  params?: Record<string, unknown>
  forward_params?: Record<string, unknown>
  inputs?: Record<string, string | string[]> | string
  description?: string
  /** 定義のバージョン 2 のパラメータの状態 (凍結, 評価の形, 零初期化, 外部の重み, 共有) */
  train?: boolean
  eval_mode?: boolean
  zero_init?: boolean | string[]
  weights?: WeightsDef
  share?: string | Record<string, string>
  ui?: Ui
}

/** モデルの定義 */
export interface Spec {
  format_version: number
  name?: string
  description?: string
  inputs: Record<string, InputDef>
  nodes: Record<string, NodeDef>
  outputs: Record<string, string>
  /** 部分モデル (保存した定義を写したもの. ノードの unit に sub.<名前> と書いて使う) */
  subgraphs?: Record<string, Subgraph>
  ui?: { outputs?: Record<string, Ui>; [key: string]: unknown }
}

/** 部分モデルを写した元 (保存した定義か同梱の例と, その名前) */
export interface SubgraphOrigin {
  kind: 'model' | 'example'
  name: string
}

/** 部分モデルの定義 (バージョンと部分モデルを除いた, 普通の定義と同じ形) */
export type Subgraph = Omit<Spec, 'format_version' | 'subgraphs'>

/** 部分モデルの部品の名前の頭 */
export const SUBGRAPH_PREFIX = 'sub.'

/** キャンバスの線 (どのノードのどのポートから, どのノードのどのポートへ) */
export interface Wire {
  id: string
  source: string
  sourcePort: string
  target: string
  targetPort: string
}

/** 部品が引数を持つか (登録簿の引数の一覧で見る) */
export function hasParam(units: Map<string, UnitSpec>, unit: string, name: string): boolean {
  return units.get(unit)?.params.some((param) => param.name === name) ?? false
}

/** 空のモデルの定義 */
export function emptySpec(name = 'model'): Spec {
  return {
    format_version: 1,
    name,
    inputs: { x: { shape: [4, 16], ui: { x: 40, y: 160 } } },
    nodes: {},
    outputs: {},
    ui: { outputs: {} },
  }
}

/** 入力元の文字 (名前か 名前:ポート) を, 名前とポートに分ける */
export function parseRef(ref: string): { name: string; port: string | null } {
  const index = ref.indexOf(':')
  if (index < 0) return { name: ref, port: null }
  return { name: ref.slice(0, index), port: ref.slice(index + 1) }
}

/** ノードの inputs を, 省略形も含めてポートごとの入力元のリストにする */
export function nodeInputs(node: NodeDef, unit: UnitSpec | undefined): Record<string, string[]> {
  const inputs = node.inputs
  if (inputs === undefined) return {}
  if (typeof inputs === 'string') {
    // 省略形は, 必須のポートがちょうど 1 つの部品はそのポート, 必須のポートが無く可変の
    // 数のポートだけの部品 (op.Add など) はそのポート (ML-ModelControl と同じ規則)
    const required = (unit?.inputs ?? []).filter((port) => !port.optional && !port.variadic)
    const port = required.length === 1 ? required[0]!.name : (unit?.inputs[0]?.name ?? 'input')
    return { [port]: [inputs] }
  }
  return Object.fromEntries(
    Object.entries(inputs).map(([port, value]) => [port, Array.isArray(value) ? value : [value]]),
  )
}

/** 出力ポートの名前 (参照のポートが無い場合は最初のポート) */
function sourcePortOf(ref: string, spec: Spec, units: Map<string, UnitSpec>): string {
  const { name, port } = parseRef(ref)
  if (name in spec.inputs) return 'out'
  if (port) return port
  const unit = units.get(spec.nodes[name]?.unit ?? '')
  return unit?.outputs[0]?.name ?? 'out'
}

/** 定義の入力元から, キャンバスの線の一覧を作る */
export function specWires(spec: Spec, units: Map<string, UnitSpec>): Wire[] {
  const wires: Wire[] = []
  for (const [name, node] of Object.entries(spec.nodes)) {
    const unit = units.get(node.unit)
    for (const [port, refs] of Object.entries(nodeInputs(node, unit))) {
      refs.forEach((ref, index) => {
        const source = parseRef(ref).name
        const sourcePort = sourcePortOf(ref, spec, units)
        wires.push({
          id: `${source}:${sourcePort}->${name}:${port}:${index}`,
          source,
          sourcePort,
          target: name,
          targetPort: port,
        })
      })
    }
  }
  for (const [name, ref] of Object.entries(spec.outputs)) {
    const source = parseRef(ref).name
    const sourcePort = sourcePortOf(ref, spec, units)
    wires.push({
      id: `${source}:${sourcePort}->output:${name}`,
      source,
      sourcePort,
      target: `output:${name}`,
      targetPort: 'in',
    })
  }
  return wires
}

/**
 * 入力の値を変えずに, 重ねる, 並べ替える, 取り出すだけの部品. 後ろの部品は入力の値をそのまま
 * 読むので, 前処理をかけた入力を読む学習済みのモデルを探すときは, これらを通ったつながりもたどる.
 * 値を変える部品 (op.Scale など) は, 前処理と違うモデルに合わせて直すために置くことがあるので,
 * たどらない. バックエンドの project.py の CARRYING_UNITS と同じにする
 */
export const CARRYING_UNITS: ReadonlySet<string> = new Set([
  'op.Stack',
  'op.Concat',
  'op.Reshape',
  'op.Permute',
  'op.Transpose',
  'op.Index',
  'op.Select',
  'op.Chunk',
  'op.CheckSize',
  'op.Detach',
  'nn.Flatten',
  'nn.Unflatten',
  'nn.Identity',
])

/**
 * 定義の入力と, その値をそのまま読むノードの組 (直接つながるものと, 値を変えない部品だけを通って
 * つながるもの). 文の番号とマスクを 1 つに重ねて渡すモデルでも, かけた前処理が分かる. ノードを
 * 書いた順に頼らず, つないだ先からさかのぼる
 */
export function inputReaders(
  spec: Spec,
  units: Map<string, UnitSpec>,
): { input: string; node: string }[] {
  const into = new Map<string, string[]>()
  for (const { source, target } of specWires(spec, units)) {
    into.set(target, [...(into.get(target) ?? []), source])
  }
  return Object.keys(spec.nodes).flatMap((node) => {
    // 輪になったつながりでも止まるように, 見た名前は 2 度たどらない
    const seen = new Set<string>()
    const found: { input: string; node: string }[] = []
    const waiting = [...(into.get(node) ?? [])].reverse()
    while (waiting.length > 0) {
      const name = waiting.pop()!
      if (seen.has(name)) continue
      seen.add(name)
      const unit = spec.nodes[name]?.unit
      if (unit === undefined) found.push({ input: name, node })
      else if (CARRYING_UNITS.has(unit)) waiting.push(...[...(into.get(name) ?? [])].reverse())
    }
    return found
  })
}

/** 出力ポートの参照の文字 (出力が 1 つの部品と入力は名前だけ) */
function refFor(spec: Spec, units: Map<string, UnitSpec>, source: string, port: string): string {
  if (source in spec.inputs) return source
  const unit = units.get(spec.nodes[source]?.unit ?? '')
  if (unit && unit.outputs.length <= 1) return source
  return `${source}:${port}`
}

/** 線を 1 本加えた定義を返す (可変の数のポートは後ろに加え, それ以外は置き換え) */
export function connect(spec: Spec, units: Map<string, UnitSpec>, wire: Omit<Wire, 'id'>): Spec {
  const ref = refFor(spec, units, wire.source, wire.sourcePort)
  if (wire.target.startsWith('output:')) {
    const output = wire.target.slice('output:'.length)
    return { ...spec, outputs: { ...spec.outputs, [output]: ref } }
  }
  const node = spec.nodes[wire.target]
  if (!node) return spec
  const unit = units.get(node.unit)
  const port = unit?.inputs.find((item) => item.name === wire.targetPort)
  const current = nodeInputs(node, unit)
  const refs = port?.variadic ? [...(current[wire.targetPort] ?? []), ref] : [ref]
  const inputs: Record<string, string | string[]> = {}
  for (const [name, values] of Object.entries({ ...current, [wire.targetPort]: refs })) {
    const variadic = unit?.inputs.find((item) => item.name === name)?.variadic
    inputs[name] = variadic ? values : values[0]!
  }
  return { ...spec, nodes: { ...spec.nodes, [wire.target]: { ...node, inputs } } }
}

/**
 * 選んでいるもの (入力かノード) から, 新しく置いたノードへの線を引いた定義
 *
 * つなぎ元の出力ポートは最初のもの (出力が複数の部品も, 最初のポートが主な出力.
 * nn.MultiheadAttention の output, nn.LSTM の output など. 参照は
 * 「ノード:ポート」になるので違えば選び直せる). 接続先は必須のポートか可変の数のポート
 * (必須のポートが複数ならその最初). 無ければそのまま. 他の必須のポートは, 同じ名前の
 * モデルの入力があればつなぐ
 */
export function connectFrom(
  spec: Spec,
  units: Map<string, UnitSpec>,
  source: string,
  target: string,
): Spec {
  const node = spec.nodes[target]
  const unit = node ? units.get(node.unit) : undefined
  if (!unit) return spec
  let sourcePort: string
  if (source in spec.inputs) sourcePort = 'out'
  else {
    const outputs = units.get(spec.nodes[source]?.unit ?? '')?.outputs ?? []
    if (outputs.length === 0) return spec
    sourcePort = outputs[0]!.name
  }
  const port =
    unit.inputs.find((item) => !item.optional && !item.variadic) ??
    unit.inputs.find((item) => item.variadic)
  if (!port) return spec
  let next = connect(spec, units, { source, sourcePort, target, targetPort: port.name })
  // 他の必須のポートは, 同じ名前のモデルの入力があればつなぐ (GNN の edge_index など)
  for (const other of unit.inputs) {
    if (
      other.name === port.name ||
      other.variadic ||
      other.optional ||
      other.name === source ||
      !(other.name in spec.inputs)
    ) {
      continue
    }
    next = connect(next, units, {
      source: other.name,
      sourcePort: 'out',
      target,
      targetPort: other.name,
    })
  }
  return next
}

/** ノードの入力か出力につないである, 入力とノードの名前 */
export function connectedNames(spec: Pick<Spec, 'nodes' | 'outputs'>): Set<string> {
  const used = new Set<string>()
  const mark = (value: unknown) => {
    if (typeof value === 'string') used.add(parseRef(value).name)
    else if (Array.isArray(value)) value.forEach(mark)
    else if (value && typeof value === 'object') Object.values(value).forEach(mark)
  }
  Object.values(spec.nodes).forEach((node) => mark(node.inputs))
  Object.values(spec.outputs).forEach(mark)
  return used
}

/** どこにもつながっていないノード (他のノードの入力にも出力にも使われていないもの) */
export function danglingNodes(spec: Spec): string[] {
  const used = connectedNames(spec)
  return Object.keys(spec.nodes).filter((name) => !used.has(name))
}

/** 線を外した定義を返す */
export function disconnect(spec: Spec, units: Map<string, UnitSpec>, wireId: string): Spec {
  const wire = specWires(spec, units).find((item) => item.id === wireId)
  if (!wire) return spec
  if (wire.target.startsWith('output:')) {
    const output = wire.target.slice('output:'.length)
    const outputs = { ...spec.outputs }
    delete outputs[output]
    // 出力の名前と位置は残す (つなぎ直せるように, 画面の情報に名前を追加)
    const uiOutputs = { ...(spec.ui?.outputs ?? {}) }
    uiOutputs[output] ??= {}
    return { ...spec, outputs, ui: { ...spec.ui, outputs: uiOutputs } }
  }
  const node = spec.nodes[wire.target]!
  const unit = units.get(node.unit)
  const current = nodeInputs(node, unit)
  const index = Number(wireId.split(':').pop())
  const refs = (current[wire.targetPort] ?? []).filter((_, position) => position !== index)
  const inputs: Record<string, string | string[]> = {}
  for (const [name, values] of Object.entries({ ...current, [wire.targetPort]: refs })) {
    if (values.length === 0) continue
    const variadic = unit?.inputs.find((item) => item.name === name)?.variadic
    inputs[name] = variadic ? values : values[0]!
  }
  return { ...spec, nodes: { ...spec.nodes, [wire.target]: { ...node, inputs } } }
}

/** 名前の空間 (入力とノード) で使われていない, 部品の名前から作った名前 */
export function freshName(spec: Spec, base: string): string {
  // 長すぎる名前の部品は短い頭にする (Hugging Face の種類, 名前で作るモデル)
  const short = base.startsWith('hf.') ? 'hf' : base.endsWith('.Model') ? base.split('.')[0]! : base
  const stem =
    short
      .split('.')
      .pop()!
      .replace(/[^A-Za-z0-9_]/g, '_')
      .replace(/^([0-9])/, '_$1')
      .toLowerCase() || 'node'
  const used = new Set([...Object.keys(spec.inputs), ...Object.keys(spec.nodes)])
  // 数字で終わる名前 (myblock_2 など) は, 番号と区別できるように _ を挟む
  const head = /[0-9]$/.test(stem) ? `${stem}_` : stem
  for (let index = 1; ; index += 1) {
    const name = `${head}${index}`
    if (!used.has(name)) return name
  }
}

/** 部品のノードを加えた定義を返す (必須の引数は既定値の無い空欄のまま) */
export function addNode(spec: Spec, unit: UnitSpec, position: { x: number; y: number }): Spec {
  const name = freshName(spec, unit.name)
  const node: NodeDef = { unit: unit.name, params: {}, inputs: {}, ui: { ...position } }
  return { ...spec, nodes: { ...spec.nodes, [name]: node } }
}

/**
 * ノードのコピーを置いた定義と, コピーの名前を返す
 *
 * 部品, 引数, 呼び出しの設定, 説明をコピーし, 入力元はコピーしない (別の所で
 * つなぐことが多いため). 名前は部品から新しく付ける
 */
export function pasteNode(
  spec: Spec,
  source: NodeDef,
  position: { x: number; y: number },
): { spec: Spec; name: string } {
  const name = freshName(spec, source.unit)
  // 共有 (share) はコピーしない (別の定義に貼ると元のノードが違うため. 共有する
  // 場合は貼った後に選び直す)
  const { share: _share, ...copy } = structuredClone(source)
  void _share
  const node: NodeDef = { ...copy, inputs: {}, ui: { ...copy.ui, ...position } }
  return { spec: { ...spec, nodes: { ...spec.nodes, [name]: node } }, name }
}

/** ノードか入力を消し, それを参照する入力元も外した定義を返す */
export function removeItem(spec: Spec, units: Map<string, UnitSpec>, name: string): Spec {
  if (name.startsWith('output:')) {
    const output = name.slice('output:'.length)
    const outputs = { ...spec.outputs }
    delete outputs[output]
    const uiOutputs = { ...(spec.ui?.outputs ?? {}) }
    delete uiOutputs[output]
    return { ...spec, outputs, ui: { ...spec.ui, outputs: uiOutputs } }
  }
  const nodes = { ...spec.nodes }
  const inputs = { ...spec.inputs }
  delete nodes[name]
  delete inputs[name]
  // 消したものを参照する入力元を, 全てのポートと出力から 1 度に外す
  const refers = (ref: string) => parseRef(ref).name === name
  const cleaned = Object.fromEntries(
    Object.entries(nodes).map(([key, node]) => {
      const current = nodeInputs(node, units.get(node.unit))
      const variadic = (port: string) =>
        units.get(node.unit)?.inputs.find((item) => item.name === port)?.variadic
      const kept: Record<string, string | string[]> = {}
      for (const [port, refs] of Object.entries(current)) {
        const left = refs.filter((ref) => !refers(ref))
        if (left.length > 0) kept[port] = variadic(port) ? left : left[0]!
      }
      return [key, node.inputs === undefined ? node : { ...node, inputs: kept }]
    }),
  )
  const outputs = Object.fromEntries(Object.entries(spec.outputs).filter(([, ref]) => !refers(ref)))
  const uiOutputs = { ...(spec.ui?.outputs ?? {}) }
  for (const output of Object.keys(spec.outputs)) {
    if (!(output in outputs)) uiOutputs[output] ??= {}
  }
  return { ...spec, nodes: cleaned, inputs, outputs, ui: { ...spec.ui, outputs: uiOutputs } }
}

/** 名前を変え, それを参照する入力元も書き換えた定義を返す */
export function renameItem(spec: Spec, oldName: string, newName: string): Spec {
  if (oldName === newName) return spec
  const rename = (ref: string) => {
    const { name, port } = parseRef(ref)
    if (name !== oldName) return ref
    return port ? `${newName}:${port}` : newName
  }
  const renameKey = <T>(record: Record<string, T>) =>
    Object.fromEntries(
      Object.entries(record).map(([key, value]) => [key === oldName ? newName : key, value]),
    )
  const nodes = Object.fromEntries(
    Object.entries(renameKey(spec.nodes)).map(([key, node]) => {
      const inputs = node.inputs
      let next: NodeDef['inputs'] = inputs
      if (typeof inputs === 'string') next = rename(inputs)
      else if (inputs)
        next = Object.fromEntries(
          Object.entries(inputs).map(([port, value]) => [
            port,
            Array.isArray(value) ? value.map(rename) : rename(value),
          ]),
        )
      return [key, { ...node, inputs: next, ...renamedShare(node, oldName, newName) }]
    }),
  )
  const outputs = Object.fromEntries(
    Object.entries(spec.outputs).map(([key, value]) => [key, rename(value)]),
  )
  return { ...spec, inputs: renameKey(spec.inputs), nodes, outputs }
}

/** 入力, ノード, 出力の名前の規則 (ML-ModelControl と同じ識別子の形) */
export function isValidName(name: string): boolean {
  return /^[A-Za-z_][A-Za-z0-9_]*$/.test(name)
}

/** 入力元に選べるもの (入力と, 他のノードの出力ポート) */
export function refOptions(
  spec: Spec,
  units: Map<string, UnitSpec>,
  exclude: string | null,
): { value: string; label: string }[] {
  // 新しく足したノードほどつなぐことが多いので, ノードは新しい順, 入力は最後
  // 選んだノード自身とその先のノード (つなぐと循環になる) は除く
  // 既につないであるものは (循環していても) 残す
  const below = exclude !== null ? downstream(spec, units, exclude) : new Set<string>()
  const node = exclude !== null ? spec.nodes[exclude] : undefined
  for (const refs of Object.values(node ? nodeInputs(node, units.get(node.unit)) : {})) {
    for (const ref of refs) below.delete(parseRef(ref).name)
  }
  const options: { value: string; label: string }[] = []
  for (const [name, node] of Object.entries(spec.nodes).reverse()) {
    if (name === exclude || below.has(name)) continue
    const outputs = units.get(node.unit)?.outputs ?? []
    if (outputs.length <= 1) {
      options.push({ value: name, label: `${name} (${node.unit})` })
    } else {
      for (const port of outputs) {
        options.push({ value: `${name}:${port.name}`, label: `${name}:${port.name}` })
      }
    }
  }
  for (const name of Object.keys(spec.inputs)) {
    options.push({ value: name, label: `${name} (入力)` })
  }
  return options
}

/** ノードの先にある (そのノードの出力を使う) ノードの名前 */
export function downstream(spec: Spec, units: Map<string, UnitSpec>, name: string): Set<string> {
  const next = new Map<string, string[]>()
  for (const wire of specWires(spec, units)) {
    const list = next.get(wire.source)
    if (list) list.push(wire.target)
    else next.set(wire.source, [wire.target])
  }
  const found = new Set<string>()
  const stack = [...(next.get(name) ?? [])]
  while (stack.length > 0) {
    const item = stack.pop()!
    if (found.has(item) || item === name) continue
    found.add(item)
    stack.push(...(next.get(item) ?? []))
  }
  return found
}

/** ノードの 1 つのポートの入力元を置き換えた定義を返す (空のリストは未接続) */
export function setPortRefs(
  spec: Spec,
  units: Map<string, UnitSpec>,
  name: string,
  port: string,
  refs: string[],
): Spec {
  const node = spec.nodes[name]
  if (!node) return spec
  const unit = units.get(node.unit)
  const current = nodeInputs(node, unit)
  const inputs: Record<string, string | string[]> = {}
  for (const [key, values] of Object.entries({ ...current, [port]: refs })) {
    if (values.length === 0) continue
    const variadic = unit?.inputs.find((item) => item.name === key)?.variadic
    inputs[key] = variadic ? values : values[0]!
  }
  return { ...spec, nodes: { ...spec.nodes, [name]: { ...node, inputs } } }
}

/** 共有元の名前 (share の値) を書き換えた share (共有しないノードは空) */
function renamedShare(node: NodeDef, oldName: string, newName: string): Partial<NodeDef> {
  const share = node.share
  if (share === undefined) return {}
  if (typeof share === 'string') return { share: share === oldName ? newName : share }
  return {
    share: Object.fromEntries(
      Object.entries(share).map(([key, ref]) => {
        const dot = ref.indexOf('.')
        const source = dot < 0 ? ref : ref.slice(0, dot)
        return [key, source === oldName ? `${newName}${ref.slice(source.length)}` : ref]
      }),
    ),
  }
}
