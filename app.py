from pathlib import Path
import hashlib
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from inference import load_bundle, predict, trends


def prepare_input(frame, text_column):
    """Keep every input row; send only valid rows to the original inference function."""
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


def main():
    st.set_page_config(page_title='Urdu Podcast Emotion Analyzer', layout='wide')
    st.title('Urdu Podcast Emotion Analyzer')
    st.caption('Text-only emotion estimates; tone and sarcasm may not be captured. Use only data you are authorized to process.')

    @st.cache_resource
    def model():
        return load_bundle(Path(__file__).resolve().parent)

    up = st.file_uploader('Upload CSV with start_s and transcript (or human_transcript)', type=['csv'])
    if up is None:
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
        options = [c for c in ['transcript', 'human_transcript'] if c in frame]
        if not options:
            raise ValueError('Missing transcript column: provide transcript or human_transcript.')
        text_column = st.selectbox('Text column to analyze', options)
        fingerprint = hashlib.sha256(up.getvalue()).hexdigest() + ':' + text_column
        if st.session_state.get('file_hash') != fingerprint:
            st.session_state.pop('result', None)
            st.session_state['file_hash'] = fingerprint
        clean, valid, status = prepare_input(frame, text_column)
        st.caption(f'Using {text_column}: {int(valid.sum())} valid clips out of {len(frame)} uploaded rows.')
        if not valid.all():
            st.warning(f'{int((~valid).sum())} invalid rows will be kept in the downloadable results but not predicted or included in the graphs.')
        if not valid.any():
            st.error('No valid clips. Check text and start_s values.')
            return
        if st.button('Analyze podcast', type='primary'):
            st.session_state.pop('result', None)
            with st.spinner('Loading trained model (cached after first use)'):
                bundle = model()
            cfg = bundle[0]
            bar = st.progress(0.0)
            started = time.monotonic()
            predictions = predict(clean, bundle, progress=bar.progress)
            result = frame.copy()
            result['predicted_emotion'] = pd.Series(pd.NA, index=result.index, dtype='string')
            result['confidence'] = np.nan
            result['prediction_status'] = status
            result['input_text_column'] = text_column
            result.loc[valid, 'predicted_emotion'] = predictions['predicted_emotion'].to_numpy()
            result.loc[valid, 'confidence'] = predictions['confidence'].to_numpy()
            result.loc[valid, 'prediction_status'] = 'Predicted'
            st.session_state['result'] = result
            st.session_state['elapsed'] = time.monotonic() - started
            st.session_state['training_text'] = cfg['training_text']
            st.session_state['classes'] = cfg['classes']
        if 'result' not in st.session_state:
            return
        r = st.session_state['result']
        if st.session_state['training_text'] != 'transcript':
            st.info('Model was trained on corrected transcripts. Performance on original transcripts has not been validated.')
        d = r.loc[r.prediction_status.eq('Predicted')].copy()
        d['start_s'] = pd.to_numeric(d.start_s)
        cols = st.columns(3)
        cols[0].metric('Predicted clips', len(d))
        cols[1].metric('Skipped rows', len(r)-len(d))
        cols[2].metric('Inference time', f"{st.session_state['elapsed']:.1f} s")
        st.dataframe(r[['start_s','predicted_emotion','confidence','prediction_status']], use_container_width=True)
        st.download_button('Download predictions CSV', r.to_csv(index=False).encode('utf-8-sig'), 'predictions.csv', 'text/csv')
        st.subheader('Emotion shares per five-minute interval (%)')
        shares = trends(d).reindex(columns=st.session_state['classes'], fill_value=0) * 100
        st.line_chart(shares)
        st.subheader('Clip-level emotion timeline')
        d = d.sort_values('start_s')
        d['minute'] = d.start_s / 60
        st.plotly_chart(px.scatter(d, x='minute', y='predicted_emotion', color='predicted_emotion', hover_data=['confidence'], labels={'minute':'Minutes from start','predicted_emotion':'Emotion'}), use_container_width=True)
    except Exception as e:
        st.error(str(e))


if __name__ == '__main__':
    main()
