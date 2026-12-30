import { describe, expect, it } from 'vitest'

import { parseShape } from './params'
import {
  addNode,
  connectFrom,
  danglingNodes,
  connect,
  disconnect,
  emptySpec,
  downstream,
  inputReaders,
  pasteNode,
  removeItem,
  refOptions,
  renameItem,
  setPortRefs,
  specWires,
  type Spec,
  type UnitSpec,
} from './graph'
import { placeholderUnits } from './subgraph'

/** テスト用の部品の定義 */
function unit(name: string, inputs: string[], outputs = ['out'], variadic = false): UnitSpec {
  return {
    name,
    category: 'test',
    source: 'test',
    description: '',
    params: [],
    inputs: inputs.map((port) => ({ name: port, description: '', optional: false, variadic })),
    outputs: outputs.map((port) => ({
      name: port,
      description: '',
      optional: false,
      variadic: false,
    })),
    forward_params: [],
    extra_params: false,
    available: true,
    reason: '',
  }
}

const units = new Map([
  ['nn.Linear', unit('nn.Linear', ['input'])],
  ['op.Add', unit('op.Add', ['xs'], ['out'], true)],
  ['nn.LSTM', unit('nn.LSTM', ['input'], ['output', 'h_n', 'c_n'])],
])

describe('graph', () => {
  it('部品を置いて線でつなぎ, 線とノードを消す', () => {
    let spec: Spec = addNode(emptySpec(), units.get('nn.Linear')!, { x: 0, y: 0 })
    expect(Object.keys(spec.nodes)).toEqual(['linear1'])
    spec = connect(spec, units, {
      source: 'x',
      sourcePort: 'out',
      target: 'linear1',
      targetPort: 'input',
    })
    expect(spec.nodes.linear1!.inputs).toEqual({ input: 'x' })
    spec = connect(spec, units, {
      source: 'linear1',
      sourcePort: 'out',
      target: 'output:y',
      targetPort: 'in',
    })
    expect(spec.outputs).toEqual({ y: 'linear1' })
    const wires = specWires(spec, units)
    expect(wires.map((wire) => wire.id)).toEqual([
      'x:out->linear1:input:0',
      'linear1:out->output:y',
    ])
    spec = disconnect(spec, units, 'x:out->linear1:input:0')
    expect(spec.nodes.linear1!.inputs).toEqual({})
    spec = removeItem(spec, units, 'linear1')
    expect(spec.nodes).toEqual({})
    expect(spec.outputs).toEqual({})
  })

  it('可変の数のポートは線を加え, 出力が複数の部品はポートの名前で参照する', () => {
    let spec: Spec = addNode(emptySpec(), units.get('op.Add')!, { x: 0, y: 0 })
    spec = addNode(spec, units.get('nn.LSTM')!, { x: 0, y: 0 })
    spec = connect(spec, units, {
      source: 'x',
      sourcePort: 'out',
      target: 'add1',
      targetPort: 'xs',
    })
    spec = connect(spec, units, {
      source: 'lstm1',
      sourcePort: 'h_n',
      target: 'add1',
      targetPort: 'xs',
    })
    expect(spec.nodes.add1!.inputs).toEqual({ xs: ['x', 'lstm1:h_n'] })
    expect(specWires(spec, units)[1]!.sourcePort).toBe('h_n')
  })

  it('名前を変えると, それを参照する入力元も変わる', () => {
    let spec: Spec = addNode(emptySpec(), units.get('nn.Linear')!, { x: 0, y: 0 })
    spec = connect(spec, units, {
      source: 'x',
      sourcePort: 'out',
      target: 'linear1',
      targetPort: 'input',
    })
    spec = { ...spec, outputs: { y: 'linear1' } }
    spec = renameItem(spec, 'x', 'features')
    spec = renameItem(spec, 'linear1', 'head')
    expect(Object.keys(spec.inputs)).toEqual(['features'])
    expect(spec.nodes.head!.inputs).toEqual({ input: 'features' })
    expect(spec.outputs).toEqual({ y: 'head' })
  })

  it('同じノードを 2 回つないだ可変のポートと出力から, 消したノードを外す', () => {
    let spec: Spec = addNode(emptySpec(), units.get('op.Add')!, { x: 0, y: 0 })
    spec = addNode(spec, units.get('nn.Linear')!, { x: 0, y: 0 })
    spec = {
      ...spec,
      nodes: {
        ...spec.nodes,
        add1: { ...spec.nodes.add1!, inputs: { xs: ['linear1', 'x', 'linear1'] } },
      },
      outputs: { y: 'linear1' },
    }
    spec = removeItem(spec, units, 'linear1')
    expect(spec.nodes.add1!.inputs).toEqual({ xs: ['x'] })
    expect(spec.outputs).toEqual({})
    // 出力の名前は残る (つなぎ直せるように)
    expect(Object.keys(spec.ui?.outputs ?? {})).toEqual(['y'])
  })
})

describe('inputs editor', () => {
  it('入力元の候補と, ポートの入力元の置き換え', () => {
    let spec: Spec = addNode(emptySpec(), units.get('nn.LSTM')!, { x: 0, y: 0 })
    spec = addNode(spec, units.get('op.Add')!, { x: 0, y: 0 })
    expect(refOptions(spec, units, 'add1').map((option) => option.value)).toEqual([
      'lstm1:output',
      'lstm1:h_n',
      'lstm1:c_n',
      'x',
    ])
    spec = setPortRefs(spec, units, 'add1', 'xs', ['x', 'lstm1:h_n'])
    expect(spec.nodes.add1!.inputs).toEqual({ xs: ['x', 'lstm1:h_n'] })
    spec = setPortRefs(spec, units, 'add1', 'xs', [])
    expect(spec.nodes.add1!.inputs).toEqual({})
  })
})

describe('params', () => {
  it('形は [4, 16] と 4, 16 のどちらでも読み, 読めない値は null', () => {
    expect(parseShape('[4, 16]')).toEqual([4, 16])
    expect(parseShape('4, 16')).toEqual([4, 16])
    expect(parseShape([2, 3])).toEqual([2, 3])
    expect(parseShape('4, a')).toBeNull()
    expect(parseShape('')).toBeNull()
    // Python の組の書き方も読み, 括弧の閉じ忘れは読まない
    expect(parseShape('(4, 3, 32, 32)')).toEqual([4, 3, 32, 32])
    expect(parseShape('[4, 3, 32, 32')).toBeNull()
    expect(parseShape('4, 16]')).toBeNull()
    expect(parseShape('(4, 16]')).toBeNull()
  })

  it('ノードのコピーは, 入力元を除いて独立に写す', () => {
    const source = {
      unit: 'nn.Linear',
      params: { in_features: 4, sizes: [1, 2] },
      inputs: 'x',
      ui: { x: 10, y: 20, note: 'keep' },
    }
    let spec: Spec = { ...emptySpec(), nodes: { linear1: source } }
    const pasted = pasteNode(spec, source, { x: 50, y: 60 })
    spec = pasted.spec
    expect(pasted.name).toBe('linear2')
    const copy = spec.nodes.linear2!
    expect(copy.inputs).toEqual({})
    expect(copy.ui).toEqual({ x: 50, y: 60, note: 'keep' })
    ;(copy.params!.sizes as number[]).push(3)
    expect(source.params.sizes).toEqual([1, 2])
  })

  it('先のノード (つなぐと循環になる) を候補から除く', () => {
    const spec: Spec = {
      ...emptySpec(),
      nodes: {
        a: { unit: 'nn.Linear', inputs: { input: 'x' } },
        b: { unit: 'nn.Linear', inputs: { input: 'a' } },
        c: { unit: 'nn.Linear', inputs: { input: 'b' } },
      },
    }
    expect([...downstream(spec, units, 'a')].sort()).toEqual(['b', 'c'])
    expect(refOptions(spec, units, 'a').map((option) => option.value)).toEqual(['x'])
    expect(refOptions(spec, units, 'c').map((option) => option.value)).toEqual(['b', 'a', 'x'])
    // 循環していても, 既につないであるものは候補に残す
    const cycle: Spec = {
      ...spec,
      nodes: { ...spec.nodes, a: { unit: 'nn.Linear', inputs: { input: 'c' } } },
    }
    expect(refOptions(cycle, units, 'a').map((option) => option.value)).toContain('c')
  })
})

describe('つなぎ方が決まる場合の線', () => {
  it('選んでいる入力かノードから, 新しいノードの最初の必須のポートに線を引く', () => {
    const units = new Map([
      ['nn.ReLU', unit('nn.ReLU', ['input'])],
      ['op.Add', unit('op.Add', ['xs'], ['out'], true)],
      ['nn.LSTM', unit('nn.LSTM', ['input'], ['output', 'h_n'])],
    ])
    let spec = addNode(emptySpec(), units.get('nn.ReLU')!, { x: 0, y: 0 })
    spec = connectFrom(spec, units, 'x', 'relu1')
    expect(spec.nodes.relu1?.inputs).toEqual({ input: 'x' })
    spec = addNode(spec, units.get('op.Add')!, { x: 0, y: 0 })
    spec = connectFrom(spec, units, 'relu1', 'add1')
    expect(spec.nodes.add1?.inputs).toEqual({ xs: ['relu1'] })
    // 出力ポートが複数のつなぎ元からは, 最初のポート (主な出力) から引く
    spec = addNode(spec, units.get('nn.LSTM')!, { x: 0, y: 0 })
    spec = addNode(spec, units.get('nn.ReLU')!, { x: 0, y: 0 })
    expect(connectFrom(spec, units, 'lstm1', 'relu2').nodes.relu2?.inputs).toEqual({
      input: 'lstm1:output',
    })
    // 他のポートは同じ名前のモデルの入力につなぐ (GNN の edge_index)
    const gcn = unit('pyg.GCNConv', ['x', 'edge_index'])
    units.set('pyg.GCNConv', gcn)
    let graph: Spec = { ...emptySpec(), inputs: { x: {}, edge_index: { dtype: 'int64' } } }
    graph = addNode(graph, gcn, { x: 0, y: 0 })
    graph = connectFrom(graph, units, 'x', 'gcnconv1')
    expect(graph.nodes.gcnconv1?.inputs).toEqual({ x: 'x', edge_index: 'edge_index' })
    // どこにもつながっていないノード
    expect(danglingNodes(spec).sort()).toEqual(['add1', 'lstm1', 'relu2'])
  })
})

describe('使えない部品の仮のポート', () => {
  it('定義の入力元から入力と出力ポートを推し量る', () => {
    const spec: Spec = {
      ...emptySpec(),
      inputs: { x: {}, edge_index: {} },
      nodes: {
        conv: { unit: 'pyg.GCNConv', inputs: { x: 'x', edge_index: 'edge_index' } },
        bert: { unit: 'hf.AutoModel', inputs: 'x' },
        head: { unit: 'nn.Linear', inputs: 'bert:pooler_output' },
      },
      outputs: { y: 'conv' },
    }
    const units = new Map([['nn.Linear', unit('nn.Linear', ['input'])]])
    const found = new Map(placeholderUnits(spec, units).map((item) => [item.name, item]))
    expect(found.get('pyg.GCNConv')?.inputs.map((port) => port.name)).toEqual(['x', 'edge_index'])
    expect(found.get('pyg.GCNConv')?.outputs.map((port) => port.name)).toEqual(['out'])
    expect(found.get('hf.AutoModel')?.outputs.map((port) => port.name)).toEqual(['pooler_output'])
    expect(found.has('nn.Linear')).toBe(false)
  })
})

describe('inputReaders', () => {
  const wide = new Map([
    ...units,
    ['op.Stack', unit('op.Stack', ['xs'], ['out'], true)],
    ['op.Reshape', unit('op.Reshape', ['input'])],
    ['op.Scale', unit('op.Scale', ['input'])],
  ])
  /** 入力 ids と mask を持つ定義 */
  const specOf = (nodes: Spec['nodes']): Spec => ({
    ...emptySpec(),
    inputs: { ids: { shape: [2, 8] }, mask: { shape: [2, 8] } },
    nodes,
  })

  it('値を変えない部品を何段通っても, 書いた順によらず, つないだ順に入力を見つける', () => {
    const spec = specOf({
      body: { unit: 'nn.Linear', inputs: 'flat' },
      flat: { unit: 'op.Reshape', inputs: 'text' },
      text: { unit: 'op.Stack', inputs: { xs: ['mask', 'ids'] } },
    })
    expect(inputReaders(spec, wide)).toEqual([
      { input: 'mask', node: 'body' },
      { input: 'ids', node: 'body' },
      { input: 'mask', node: 'flat' },
      { input: 'ids', node: 'flat' },
      { input: 'mask', node: 'text' },
      { input: 'ids', node: 'text' },
    ])
  })

  it('値を変える部品の先はたどらず, 同じ入力は 1 度だけ数える', () => {
    const spec = specOf({
      scaled: { unit: 'op.Scale', inputs: 'ids' },
      body: { unit: 'nn.Linear', inputs: 'scaled' },
      text: { unit: 'op.Stack', inputs: { xs: ['ids', 'ids'] } },
    })
    expect(inputReaders(spec, wide)).toEqual([
      { input: 'ids', node: 'scaled' },
      { input: 'ids', node: 'text' },
    ])
  })

  it('輪になったつながりでも止まる', () => {
    const spec = specOf({
      first: { unit: 'op.Stack', inputs: { xs: ['second', 'ids'] } },
      second: { unit: 'op.Reshape', inputs: 'first' },
    })
    expect(inputReaders(spec, wide)).toEqual([
      { input: 'ids', node: 'first' },
      { input: 'ids', node: 'second' },
    ])
  })
})
