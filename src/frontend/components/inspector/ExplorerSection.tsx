import { useState } from 'react';
import { useUpstreamModels } from '../explorers/useRunSummaries';
import TrainingExplorer from '../explorers/TrainingExplorer';
import ErrorExplorer from '../explorers/ErrorExplorer';
import SliceExplorer from '../explorers/SliceExplorer';
import type { HyperParams, PostprocessingKind } from '../../types';

const TEXT: Record<string, { title: string; body: string }> = {
  training_explorer: {
    title: 'Open Training Explorer',
    body: 'Interactive training curves (val/train error, loss, LR, gradient norm, epoch time) over epochs or wall-clock time, with a convergence / overfitting verdict and an equal-compute comparison.',
  },
  error_explorer: {
    title: 'Open Error Explorer',
    body: 'Per-test-chunk error analysis: head-to-head scatter of two models, error distributions, per-geometry errors, hardest chunks and their per-step error. Click a chunk to use its index for videos or the report.',
  },
  slice_explorer: {
    title: 'Open Slice Explorer',
    body: 'Scrub test case, plane, slice position and forecast step and compare all connected models on the same slice (ground truth | prediction | error).',
  },
};

/** Inspector body of the three explorer nodes: a launcher for the full-screen explorer. */
export default function ExplorerSection({ id, kind, hyperparams }: { id: string; kind: PostprocessingKind; hyperparams: HyperParams }) {
  const [open, setOpen] = useState(false);
  const models = useUpstreamModels(id);
  const t = TEXT[kind];
  return (
    <div className="slice-video">
      <p className="muted">{t.body}</p>
      <p className="muted">
        Reads the newest stored training of each connected regressor from disk, so after a reload + workflow load no Run is needed.
      </p>
      {models.length === 0 ? (
        <p className="callout callout--error">Connect one or more trained field-model regressors (Finite Graph v4, DNN, PINN, …) to this node.</p>
      ) : (
        <>
          <p className="muted">{models.length} models: {models.map((m) => m.label).join(', ')}</p>
          <button type="button" className="btn btn--primary btn--sm" onClick={() => setOpen(true)}>{t.title}</button>
        </>
      )}
      {open && kind === 'training_explorer' && <TrainingExplorer id={id} models={models} onClose={() => setOpen(false)} />}
      {open && kind === 'error_explorer' && <ErrorExplorer id={id} models={models} onClose={() => setOpen(false)} />}
      {open && kind === 'slice_explorer' && <SliceExplorer id={id} models={models} hyperparams={hyperparams} onClose={() => setOpen(false)} />}
    </div>
  );
}
