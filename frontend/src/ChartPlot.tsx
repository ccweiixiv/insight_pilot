import Plot from 'react-plotly.js'

export default function ChartPlot({ figure, title }: { figure: { data: unknown[]; layout: object }; title: string }) {
  return <Plot data={figure.data as never[]} layout={{...figure.layout, autosize: true}}
    useResizeHandler style={{width: '100%', height: '360px'}}
    config={{responsive: true, displaylogo: false,
      toImageButtonOptions: {format: 'png', filename: title}}}/>
}
