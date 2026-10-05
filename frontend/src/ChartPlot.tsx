import Plot from 'react-plotly.js'

export default function ChartPlot({ figure, title }: { figure: { data: unknown[]; layout: object }; title: string }) {
  const trace = figure.data[0] as { type?: string; x?: unknown[] } | undefined
  const columns = trace?.type === 'heatmap' ? trace.x?.length || 0 : 0
  const size = columns ? Math.max(360, columns * 42 + 160) : 360
  return <div style={{overflowX: 'auto'}}><Plot data={figure.data as never[]}
    layout={{...figure.layout, autosize: true}}
    useResizeHandler style={{width: '100%', minWidth: columns ? `${size}px` : undefined, height: `${size}px`}}
    config={{responsive: true, displaylogo: false,
      toImageButtonOptions: {format: 'png', filename: title}}}/></div>
}
