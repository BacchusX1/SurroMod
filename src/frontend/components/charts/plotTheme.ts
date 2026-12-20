import type { Theme } from '../../types';

/** Series colours: blue-ish primary, amber secondary — distinguishable in both themes. */
export const SERIES = { primary: '#3b82f6', secondary: '#f59e0b', tertiary: '#10b981' };

export function plotColors(theme: Theme) {
  return theme === 'dark'
    ? { text: '#cbd5e1', muted: '#94a3b8', grid: 'rgba(148,163,184,0.16)', plot: 'rgba(15,23,42,0.35)' }
    : { text: '#1e293b', muted: '#475569', grid: 'rgba(71,85,105,0.16)', plot: 'rgba(241,245,249,0.7)' };
}

export function baseLayout(
  theme: Theme,
  title: string,
  extra: Partial<Plotly.Layout> = {},
): Partial<Plotly.Layout> {
  const c = plotColors(theme);
  const axis = { color: c.muted, gridcolor: c.grid, zerolinecolor: c.grid };
  const { xaxis, yaxis, yaxis2, ...rest } = extra;
  return {
    title: { text: title, font: { size: 12, color: c.text }, x: 0.02, xanchor: 'left' },
    paper_bgcolor: 'transparent',
    plot_bgcolor: c.plot,
    font: { color: c.text, size: 11, family: 'Inter, system-ui, sans-serif' },
    margin: { l: 52, r: 16, t: 34, b: 40 },
    legend: { font: { size: 10 }, bgcolor: 'rgba(0,0,0,0)', orientation: 'h', y: -0.22 },
    xaxis: { ...axis, ...xaxis },
    yaxis: { ...axis, ...yaxis },
    ...(yaxis2 ? { yaxis2: { ...axis, ...yaxis2 } } : {}),
    ...rest,
  };
}

export const plotConfig: Partial<Plotly.Config> = {
  displaylogo: false,
  responsive: true,
  modeBarButtonsToRemove: ['lasso2d', 'select2d', 'toImage'],
};
