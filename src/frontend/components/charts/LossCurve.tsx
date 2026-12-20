import Plot from 'react-plotly.js';
import useStore from '../../store';
import { SERIES, baseLayout, plotConfig } from './plotTheme';

/** Training loss and validation rel-L2 per epoch (Finite Graph v4). */
export default function LossCurve({ trainLoss, valRelL2 }: { trainLoss: number[]; valRelL2: (number | null)[] }) {
  const theme = useStore((s) => s.theme);
  const epochs = trainLoss.map((_, i) => i + 1);
  const hasVal = valRelL2.some((v) => v != null);

  return (
    <Plot
      data={[
        { x: epochs, y: trainLoss, type: 'scatter', mode: 'lines', name: 'train loss', line: { color: SERIES.primary, width: 2 } },
        ...(hasVal
          ? [{
              x: epochs, y: valRelL2, type: 'scatter' as const, mode: 'lines' as const, name: 'val rel-L2',
              yaxis: 'y2', line: { color: SERIES.secondary, width: 2 },
            }]
          : []),
      ]}
      layout={baseLayout(theme, 'Training history', {
        xaxis: { title: { text: 'epoch' } },
        yaxis: { title: { text: 'train loss' }, type: 'log' },
        ...(hasVal ? { yaxis2: { title: { text: 'val rel-L2' }, overlaying: 'y', side: 'right', showgrid: false } } : {}),
        margin: { l: 52, r: hasVal ? 52 : 16, t: 34, b: 40 },
      })}
      config={plotConfig}
      useResizeHandler
      style={{ width: '100%', height: 260 }}
    />
  );
}
