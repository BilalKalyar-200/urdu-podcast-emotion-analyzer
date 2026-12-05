from pathlib import Path
import hashlib
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from inference import load_bundle, predict


# A single color per emotion, shared across every chart.
COLORS = {
    'sad': '#6285D4', 'happy': '#F5BD4F', 'disgust': '#8BA83F',
    'surprise': '#C38AF5', 'fear': '#8858BC', 'anger': '#F05B62',
    'contempt': '#D88D61', 'sarcastic': '#F08ECA', 'neutral': '#9CA3AF',
    'excited': '#FF9138', 'sympathetic': '#49B9C5', 'hopeful': '#39C98B',
}
REVIEWED_VALUES = {'true', 'yes', '1', '1.0', 'done'}


def normalize_emotion(series):
    return series.astype('string').str.strip().str.lower().replace(
        {'happiness': 'happy', 'sadness': 'sad', '': pd.NA})


def prepare_input(frame, text_column):
    start = pd.to_numeric(frame['start_s'], errors='coerce')
    text = frame[text_column].astype('string').str.strip()
    time_ok = start.notna() & np.isfinite(start) & start.ge(0)
    text_ok = text.notna() & text.ne('').fillna(False)
    valid = (time_ok & text_ok).to_numpy(dtype=bool)
    status = np.select(
        [~time_ok.to_numpy(dtype=bool) & ~text_ok.to_numpy(dtype=bool),
         ~time_ok.to_numpy(dtype=bool), ~text_ok.to_numpy(dtype=bool)],
        ['Invalid timestamp and missing text', 'Invalid timestamp', 'Missing text'],
        default='Ready')
    clean = pd.DataFrame({'start_s': start, 'transcript': text}).iloc[np.flatnonzero(valid)].copy()
    return clean, valid, status


def add_evaluation(result, classes):
    """Evaluate only predicted rows with valid human labels, never Qwen labels."""
    r = result.copy()
    r['evaluation_human_label'] = pd.Series(pd.NA, index=r.index, dtype='string')
    r['correct_prediction'] = pd.Series(pd.NA, index=r.index, dtype='boolean')
    if 'human_label' not in r:
        return r, None
    actual = normalize_emotion(r['human_label'])
    eligible = r['prediction_status'].eq('Predicted') & actual.isin(classes)
    if 'reviewed' in r:
        eligible &= r['reviewed'].astype('string').str.strip().str.lower().isin(REVIEWED_VALUES)
    if not eligible.any():
        return r, None
    r.loc[eligible, 'evaluation_human_label'] = actual.loc[eligible]
    r.loc[eligible, 'correct_prediction'] = (
        actual.loc[eligible] == r.loc[eligible, 'predicted_emotion']).to_numpy(dtype=bool)
    # Fixed class order, matching notebook metrics with zero_division=0.
    cm = pd.crosstab(actual.loc[eligible], r.loc[eligible, 'predicted_emotion']).reindex(
        index=classes, columns=classes, fill_value=0).to_numpy(dtype=int)
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    n = int(cm.sum())
    report = pd.DataFrame({'Emotion': classes, 'Precision': precision, 'Recall': recall,
                           'F1': f1, 'Support': support, 'Predicted': predicted})
    return r, {'matrix': cm, 'n': n, 'correct': int(tp.sum()), 'accuracy': tp.sum() / n,
               'macro_f1': f1.mean(), 'uar': recall.mean(), 'report': report,
               'present': int((support > 0).sum()), 'majority_share': support.max() / n}


def emotion_shares(predicted, classes):
    bins = (predicted['start_s'] // 300).astype(int) * 5
    counts = pd.crosstab(bins, predicted['predicted_emotion']).reindex(columns=classes, fill_value=0)
    # Missing intervals are not zero-emotion observations; leave gaps in the line chart.
    full_index = range(int(counts.index.min()), int(counts.index.max()) + 5, 5)
    # Guard against a malformed timestamp producing an enormous range.
    if len(full_index) <= 2000:
        counts = counts.reindex(full_index, fill_value=0)
    totals = counts.sum(axis=1)
    shares = counts.div(totals.replace(0, np.nan), axis=0) * 100
    return shares, totals


def transition_counts(result, classes):
    """Count adjacent predicted clips without bridging invalid rows or known segment gaps."""
    r = result.copy()
    r['_seconds'] = pd.to_numeric(r['start_s'], errors='coerce')
    r['_row'] = np.arange(len(r))
    valid_time = r['_seconds'].notna() & np.isfinite(r['_seconds']) & r['_seconds'].ge(0)
    ordered = r.loc[valid_time].sort_values(['_seconds', '_row']).copy()
    if 'segment_id' in ordered:
        ids = pd.to_numeric(ordered['segment_id'], errors='coerce')
        if ids.notna().all() and np.isfinite(ids).all() and ids.mod(1).eq(0).all() and ids.is_unique:
            adjacent = ids.diff().eq(1)
            basis = 'Consecutive numeric segment IDs in timestamp order.'
        else:
            adjacent = ordered['_row'].diff().abs().eq(1)
            basis = 'Adjacent uploaded rows in timestamp order; reliable numeric segment IDs were unavailable.'
    else:
        adjacent = ordered['_row'].diff().abs().eq(1)
        basis = 'Adjacent uploaded rows in timestamp order; segment IDs were unavailable.'
    current = ordered['predicted_emotion']
    previous = current.shift(1)
    ready = ordered['prediction_status'].eq('Predicted')
    pairs = adjacent & ready & ready.shift(1, fill_value=False) & previous.isin(classes) & current.isin(classes)
    counts = pd.crosstab(previous.loc[pairs], current.loc[pairs]).reindex(
        index=classes, columns=classes, fill_value=0).to_numpy(dtype=int)
    return counts, basis


def heatmap(matrix, classes, *, x_title, y_title, percent=False, counts=None):
    values = np.asarray(matrix, dtype=float)
    custom = values if counts is None else counts
    suffix = '%' if percent else ''
    fig = go.Figure(go.Heatmap(
        z=values, x=classes, y=classes, customdata=custom,
        colorscale='Blues', zmin=0, zmax=100 if percent else None,
        colorbar=dict(title='Percent' if percent else 'Clips'),
        hovertemplate=y_title + ': %{y}<br>' + x_title + ': %{x}<br>' +
        ('Share: %{z:.1f}%<br>Transitions: %{customdata}' if percent else 'Clips: %{z:.0f}') + '<extra></extra>',
        hoverongaps=False))
    # Show numbers in the cells, including zero, without relying on newer Plotly texttemplate.
    max_value = 100 if percent else max(1, float(np.nanmax(values)))
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            if np.isfinite(value):
                label = f'{value:.0f}{suffix}'
                fig.add_annotation(x=classes[j], y=classes[i], text=label, showarrow=False,
                                   font=dict(size=10, color='white' if value > max_value * .55 else '#16263C'))
    fig.update_xaxes(title=x_title, tickangle=-40, side='bottom')
    fig.update_yaxes(title=y_title, autorange='reversed')
    fig.update_layout(height=560, margin=dict(l=15, r=15, t=20, b=20))
    return fig


def render_dashboard(result, elapsed, classes, training_text):
    r, evaluation = add_evaluation(result, classes)
    d = r.loc[r['prediction_status'].eq('Predicted')].copy()
    d['start_s'] = pd.to_numeric(d['start_s'])
    d = d.sort_values('start_s', kind='stable')
    d['minute'] = d['start_s'] / 60
    d['confidence_pct'] = d['confidence'] * 100
    cols = st.columns(4)
    cols[0].metric('Predicted clips', len(d))
    cols[1].metric('Skipped rows', len(r) - len(d))
    cols[2].metric('Inference time', f'{elapsed:.1f} s')
    cols[3].metric('Average confidence', f"{d['confidence_pct'].mean():.1f}%")
    st.caption('Inference time excludes initial model loading. Confidence is the maximum model probability, not a guarantee of correctness.')
    if training_text != 'transcript':
        st.info('Model was trained on corrected transcripts. Performance on original transcripts has not been validated.')

    st.subheader('Emotion distribution')
    counts = d['predicted_emotion'].value_counts().reindex(classes, fill_value=0)
    fig = go.Figure(go.Bar(x=classes, y=counts.values, marker_color=[COLORS[c] for c in classes],
                           hovertemplate='%{x}: %{y} clips<extra></extra>'))
    fig.update_layout(xaxis_title='Predicted emotion', yaxis_title='Clips', height=350, margin=dict(t=15))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader('Emotion shares per five-minute interval (%)')
    shares, totals = emotion_shares(d, classes)
    fig = go.Figure()
    for emotion in classes:
        fig.add_trace(go.Scatter(x=shares.index, y=shares[emotion], name=emotion, mode='lines+markers',
                                 line=dict(color=COLORS[emotion]), marker=dict(size=5), connectgaps=False,
                                 customdata=totals.values,
                                 hovertemplate='%{x} min bin<br>' + emotion + ': %{y:.1f}%<br>Clips in bin: %{customdata}<extra></extra>'))
    fig.update_xaxes(title='Five-minute bin start (minutes)', rangemode='nonnegative', dtick=5)
    fig.update_yaxes(title='Share (%)', range=[0, 100], ticksuffix='%')
    fig.update_layout(height=410, legend=dict(orientation='h', y=-.25), margin=dict(t=15))
    st.plotly_chart(fig, use_container_width=True)
    st.caption('Each clip is assigned to the bin containing its start time. Shares sum to 100% in each populated bin. Bins with few clips can have large swings.')

    st.subheader('Clip-level emotion timeline')
    fig = px.scatter(d, x='minute', y='predicted_emotion', color='predicted_emotion',
                     color_discrete_map=COLORS, category_orders={'predicted_emotion': classes},
                     hover_data={'confidence_pct': ':.1f', 'minute': ':.2f'},
                     labels={'minute': 'Minutes from start', 'predicted_emotion': 'Emotion',
                             'confidence_pct': 'Confidence (%)'})
    fig.update_xaxes(rangemode='nonnegative')
    fig.update_layout(height=450, margin=dict(t=15))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader('Prediction confidence over time')
    fig = px.scatter(d, x='minute', y='confidence_pct', color='predicted_emotion',
                     color_discrete_map=COLORS, category_orders={'predicted_emotion': classes},
                     labels={'minute': 'Minutes from start', 'confidence_pct': 'Confidence (%)',
                             'predicted_emotion': 'Emotion'})
    fig.add_hline(y=float(d['confidence_pct'].mean()), line_dash='dash',
                  annotation_text='Episode mean', annotation_position='top left')
    fig.update_xaxes(rangemode='nonnegative')
    fig.update_yaxes(range=[0, 100], ticksuffix='%')
    fig.update_layout(height=360, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader('Predicted emotion transitions')
    counts, basis = transition_counts(r, classes)
    if counts.sum():
        totals = counts.sum(axis=1, keepdims=True)
        percentages = np.divide(counts * 100.0, totals, out=np.full(counts.shape, np.nan), where=totals > 0)
        st.plotly_chart(heatmap(percentages, classes, x_title='Next emotion', y_title='Current emotion',
                                percent=True, counts=counts), use_container_width=True)
        st.caption(f'{int(counts.sum())} transitions. {basis} Skipped clips and known segment gaps are not bridged. Blank rows have no outgoing transitions.')
    else:
        st.info('No eligible adjacent predicted clips are available for transition analysis.')

    st.subheader('Evaluation against human labels')
    if evaluation is None:
        st.info('No eligible human annotations were found. Predictions, confidence and temporal analysis remain available. Accuracy, macro-F1, UAR and confusion matrix require valid human_label values on predicted rows. If reviewed is present, only reviewed rows are evaluated.')
    else:
        e = evaluation
        st.caption(f"Evaluated {e['n']} of {len(d)} predicted clips; {e['present']} of {len(classes)} emotions appear in the human reference.")
        if 'reviewed' not in r:
            st.caption('No reviewed column was provided; valid human_label values are treated as the supplied reference annotations.')
        a, b, c, f = st.columns(4)
        a.metric('Accuracy', f"{e['accuracy']:.2%}")
        b.metric('Macro-F1', f"{e['macro_f1']:.2%}")
        c.metric('UAR', f"{e['uar']:.2%}")
        f.metric('Correct predictions', f"{e['correct']}/{e['n']}")
        st.caption(f"Macro-F1 and UAR average over all {len(classes)} model classes, with undefined scores set to zero, matching the notebook. Absent emotions can lower these episode scores. The majority-reference baseline is {e['majority_share']:.1%} accuracy. These metrics describe only this uploaded episode, not the full held-out test set.")
        st.markdown('**Human versus predicted emotion distribution**')
        cm = e['matrix']
        fig = go.Figure([
            go.Bar(name='Human labels', x=classes, y=cm.sum(axis=1), marker_color='#8497B0'),
            go.Bar(name='Predicted labels', x=classes, y=cm.sum(axis=0), marker_color='#39BDA6')])
        fig.update_layout(barmode='group', yaxis_title='Evaluated clips', height=360, margin=dict(t=15))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('**Confusion matrix (clip counts)**')
        st.plotly_chart(heatmap(cm, classes, x_title='Predicted emotion', y_title='Human emotion'), use_container_width=True)
        st.markdown('**Per-class classification metrics**')
        st.dataframe(e['report'].style.format({'Precision': '{:.3f}', 'Recall': '{:.3f}', 'F1': '{:.3f}'}),
                     use_container_width=True, hide_index=True)

    st.subheader('Detailed clip predictions')
    display_cols = [c for c in ['segment_id', 'start_s', 'human_label', 'predicted_emotion', 'confidence',
                                'correct_prediction', 'prediction_status'] if c in r]
    if evaluation is None:
        display_cols = [c for c in display_cols if c != 'correct_prediction']
    st.dataframe(r[display_cols], use_container_width=True, hide_index=True,
                 column_config={'confidence': st.column_config.ProgressColumn('Confidence', min_value=0.0, max_value=1.0, format='%.3f')})
    st.download_button('Download predictions CSV', r.to_csv(index=False).encode('utf-8-sig'),
                       'predictions.csv', 'text/csv')


@st.cache_resource
def model():
    return load_bundle(Path(__file__).resolve().parent)


def main():
    st.set_page_config(page_title='Urdu Podcast Emotion Analyzer', layout='wide')
    st.title('Urdu Podcast Emotion Analyzer')
    st.caption('Text-only emotion estimates. Tone and sarcasm may not be captured. Use only data you are authorized to process on this service.')
    up = st.file_uploader('Upload a single episode CSV with start_s and transcript (or human_transcript)', type=['csv'])
    if up is None:
        st.session_state.pop('analysis_result', None)
        st.session_state.pop('file_hash', None)
        st.info('Human labels are optional. Upload transcripts for predictions, or include human_label for evaluation. No dataset is bundled with this app.')
        return
    try:
        frame = pd.read_csv(up, encoding='utf-8-sig').reset_index(drop=True)
        frame.columns = frame.columns.str.strip()
        if frame.columns.duplicated().any():
            raise ValueError('CSV contains duplicate column names.')
        if frame.empty:
            raise ValueError('CSV is empty.')
        if 'start_s' not in frame:
            raise ValueError('Missing columns: start_s')
        options = [c for c in ['human_transcript', 'transcript'] if c in frame]
        if not options:
            raise ValueError('Missing transcript column: provide transcript or human_transcript.')
        if 'episode' in frame and frame['episode'].astype('string').str.strip().replace('', pd.NA).nunique() > 1:
            raise ValueError('Upload one episode at a time to keep temporal analysis meaningful.')
        text_column = st.selectbox('Text column to analyze', options)
        fingerprint = hashlib.sha256(up.getvalue()).hexdigest() + ':' + text_column
        if st.session_state.get('file_hash') != fingerprint:
            st.session_state.pop('analysis_result', None)
            st.session_state['file_hash'] = fingerprint
        clean, valid, status = prepare_input(frame, text_column)
        st.caption(f'Using {text_column}: {int(valid.sum())} valid clips out of {len(frame)} uploaded rows.')
        if not valid.all():
            st.warning(f'{int((~valid).sum())} invalid rows will be retained in the download but excluded from predictions and graphs.')
        if not valid.any():
            st.error('No valid clips. Check text and start_s values.')
            return
        if st.button('Analyze podcast', type='primary'):
            st.session_state.pop('analysis_result', None)
            with st.spinner('Loading trained model (cached after first use)'):
                bundle = model()
            cfg = bundle[0]
            bar = st.progress(0.0, text='Predicting clip emotions')
            started = time.monotonic()
            predictions = predict(clean, bundle, progress=lambda value: bar.progress(float(value), text='Predicting clip emotions'))
            elapsed = time.monotonic() - started
            bar.progress(1.0, text='Analysis complete')
            result = frame.copy()
            result['predicted_emotion'] = pd.Series(pd.NA, index=result.index, dtype='string')
            result['confidence'] = np.nan
            result['prediction_status'] = status
            result['input_text_column'] = text_column
            result.loc[valid, 'predicted_emotion'] = predictions['predicted_emotion'].to_numpy()
            result.loc[valid, 'confidence'] = predictions['confidence'].to_numpy()
            result.loc[valid, 'prediction_status'] = 'Predicted'
            st.session_state['analysis_result'] = (result, elapsed, list(cfg['classes']), cfg['training_text'])
        if 'analysis_result' in st.session_state:
            render_dashboard(*st.session_state['analysis_result'])
    except Exception as exc:
        st.error(f'Unable to analyze this CSV: {exc}')


if __name__ == '__main__':
    main()
