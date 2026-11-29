import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import binom

st.set_page_config(page_title='Transaction Monitor', layout='wide')

MODEL_FILE = 'model.joblib'
REFERENCE_FILE = 'reference_stats.json'
DEMO_FILE = 'new_transactions.csv'

# Columns the stream must contain, and the human-readable name of each.
INPUT_COLUMNS = {
    'amount': 'Amount',
    'customer_typical_amount': "Customer's typical amount",
    'transactions_last_hour': 'Transactions in the last hour',
    'minutes_since_previous': 'Minutes since previous transaction',
    'account_age_days': 'Account age (days)',
}
REQUIRED_COLUMNS = ['transaction_id'] + list(INPUT_COLUMNS)

# Review-volume monitor settings
MIN_ROWS_FOR_VOLUME_CHECK = 50     # don't judge the review rate on a handful of rows
VOLUME_ALERT_PROB = 0.999          # alert only if this volume is very unlikely under the budget
PSI_MAJOR_SHIFT = 0.25             # industry rule of thumb: PSI > 0.25 = major population shift
# Invalid-data circuit breaker
MAX_INVALID_SHARE = 0.20           # if >20% of rows can't be scored, the feed itself is broken
MIN_ROWS_FOR_INVALID_CHECK = 20


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_bundle(path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        bundle = joblib.load(path)
    version_warnings = [str(w.message) for w in caught
                        if 'version' in str(w.message).lower()]
    return bundle, version_warnings


@st.cache_data
def load_reference(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


try:
    bundle, version_warnings = load_bundle(MODEL_FILE)
    model = bundle['model']
    history_scores = np.asarray(bundle['history_scores'])
    features = bundle['features']
except FileNotFoundError:
    st.error(f'**The model file `{MODEL_FILE}` was not found, so no transactions can be scored.**\n\n'
             f'What to do: add `{MODEL_FILE}` (created by the Colab training notebook) to the same '
             'folder / GitHub repo as `app.py`, then reboot the app.')
    st.stop()
except (KeyError, TypeError):
    st.error(f'**`{MODEL_FILE}` does not contain the expected model, history scores and feature list.**\n\n'
             'What to do: re-run the training notebook and upload the `model.joblib` it produces.')
    st.stop()
except Exception as e:  # corrupted file, incompatible library versions, ...
    st.error(f'**The model could not be loaded** ({type(e).__name__}: {e}).\n\n'
             'What to do: make sure `requirements.txt` pins the same scikit-learn version used in the '
             'training notebook, then reboot the app. No transactions have been scored.')
    st.stop()

reference = load_reference(REFERENCE_FILE)

if version_warnings:
    st.warning('**The model was saved with a different scikit-learn version than the one running here.** '
               'Scores may differ from the ones validated in the notebook. What to do: pin the notebook\'s '
               'scikit-learn version in `requirements.txt` and reboot the app.')


# ---------------------------------------------------------------- scoring
def build_features(amount, typical, last_hour, gap, age):
    return pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]


def score(amount, typical, last_hour, gap, age):
    """Turn one transaction into the five features and return its anomaly score.

    Only call with values that passed validate_row(). As a last line of defence we
    refuse to score non-finite features: this scikit-learn version happily scores NaN,
    which would silently turn missing data into a low ('ok') score.
    """
    row = build_features(amount, typical, last_hour, gap, age)
    if not np.isfinite(row.to_numpy(dtype=float)).all():
        raise ValueError('non-finite feature value')
    return -model.score_samples(row)[0]


def validate_row(values, raw):
    """Return a list of plain-English problems for one transaction (empty list = OK to score)."""
    problems = []
    for col, label in INPUT_COLUMNS.items():
        v = values[col]
        if pd.isna(v):
            if pd.isna(raw[col]) or str(raw[col]).strip() == '':
                problems.append(f'{label} is missing')
            else:
                problems.append(f"{label} is not a number ('{raw[col]}')")
    if problems:
        return problems
    if values['amount'] <= 0:
        problems.append('Amount is zero or negative (refund/reversal?) - the model only scores purchases')
    if values['customer_typical_amount'] <= 0:
        problems.append("Customer's typical amount is zero or negative - ratio can't be computed")
    if values['transactions_last_hour'] < 0 or values['transactions_last_hour'] != int(values['transactions_last_hour']):
        problems.append('Transactions in the last hour must be a whole number >= 0')
    if values['minutes_since_previous'] < 0:
        problems.append('Minutes since previous transaction is negative')
    if values['account_age_days'] < 0:
        problems.append('Account age is negative')
    return problems


def psi(values, ref):
    """Population Stability Index of new feature values against the training history."""
    edges = np.asarray(ref['edges'])
    expected = np.asarray(ref['ref_share'])
    counts = np.bincount(np.searchsorted(edges, values, side='right'), minlength=len(expected))
    actual = counts / counts.sum()
    e = np.clip(expected, 1e-4, None)
    a = np.clip(actual, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def volume_check(n_scored, n_flagged, budget):
    """Is the review volume consistent with the budget the cutoff was set for?"""
    if n_scored < MIN_ROWS_FOR_VOLUME_CHECK:
        return None
    hi = binom.ppf(VOLUME_ALERT_PROB, n_scored, budget)
    lo = binom.ppf(1 - VOLUME_ALERT_PROB, n_scored, budget)
    if n_flagged > hi:
        return 'high'
    if n_scored * budget >= 10 and n_flagged < lo:
        return 'low'
    return None


def volume_message(kind, n_scored, n_flagged, pct):
    rate = 100 * n_flagged / n_scored
    expected = n_scored * pct / 100
    if kind == 'high':
        return (f'**Review volume is far above budget: {n_flagged} of {n_scored} scored transactions '
                f'({rate:.1f}%) are going to review, but the cutoff was set to send about {pct}% '
                f'(~{expected:.0f}).** This is too many to be chance - today\'s transactions no longer '
                'look like the history the cutoff was calibrated on, so the score cutoff is not '
                'reliable for this batch.')
    return (f'**Review volume is far below budget: only {n_flagged} of {n_scored} scored transactions '
            f'({rate:.1f}%) are going to review, versus about {pct}% (~{expected:.0f}) expected.** '
            'This usually means the incoming data has changed (e.g. a field is now constant or in '
            'different units), so risky transactions may be slipping through as "ok".')


VOLUME_ACTIONS = (
    '**What to do:**\n'
    '1. Check the feed with the data team first: a change of units/currency, a renamed or re-defined '
    'field, or a new merchant/channel causes exactly this pattern (see the shifted inputs below).\n'
    '2. If the feed is correct and this is a real event (e.g. a sales day), tell the fraud-operations '
    'lead the expected queue size and work the queue **highest score first** (the "Sent to review" '
    'table is sorted by score when the stream finishes). Do not quietly lower the review share to make the queue fit without their sign-off.\n'
    '3. If the shift persists for more than a few days, the model and its cutoff must be retrained / '
    're-calibrated on recent transactions.'
)


# ---------------------------------------------------------------- sidebar
st.title('Transaction Monitor')
st.write('Each new transaction is scored by Isolation Forest. '
         'If the score is above the cutoff, it goes to review.')

pct = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10, 4)
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('The cutoff is set from past transactions: '
                   'a transaction scoring above it is more unusual than '
                   f'{100 - pct}% of history. It only produces a {pct}% review rate '
                   'if new transactions look like the history.')

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])

# ---------------------------------------------------------------- tab 1
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=0.01, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=0.01, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', min_value=0, value=1)
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=120.0)
    age = c2.number_input('Account age (days)', min_value=0, value=700)

    if st.button('Score this transaction'):
        values = {'amount': amount, 'customer_typical_amount': typical, 'transactions_last_hour': last_hour,
                  'minutes_since_previous': gap, 'account_age_days': age}
        problems = validate_row(values, values)
        if problems:
            st.error('**Not scored:** ' + '; '.join(problems) + '. Correct the inputs and try again.')
        else:
            s = score(amount, typical, last_hour, gap, age)
            if s > cutoff:
                st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
            else:
                st.success(f'Not flagged  (score {s:.3f}, cutoff {cutoff:.3f})')
            share = (history_scores < s).mean() * 100
            st.write(f'This is more unusual than {share:.0f}% of past transactions.')
            st.caption('The score measures how unusual a transaction is, not the probability of fraud. '
                       '"Not flagged" does not mean the transaction has been verified.')


# ---------------------------------------------------------------- tab 2
def read_stream(uploaded):
    """Read the CSV; return (DataFrame, None) or (None, error message)."""
    source = uploaded if uploaded is not None else DEMO_FILE
    name = uploaded.name if uploaded is not None else DEMO_FILE
    try:
        df = pd.read_csv(source, dtype=str, keep_default_na=False, na_values=[''])
    except FileNotFoundError:
        return None, (f'**The demonstration file `{DEMO_FILE}` was not found.** '
                      'What to do: upload a transactions CSV above, or add the file to the repo.')
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as e:
        return None, (f'**`{name}` could not be read as a CSV file** ({type(e).__name__}). '
                      'What to do: export the transactions again as a comma-separated file with a header row.')
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, (f'**`{name}` is missing required column(s): {", ".join(f"`{c}`" for c in missing)}.** '
                      'No transactions were scored, because the model cannot work without these inputs. '
                      f'Columns found: {", ".join(f"`{c}`" for c in df.columns)}.\n\n'
                      'What to do: ask whoever produces the file to restore the column(s) with exactly these '
                      f'names ({", ".join(f"`{c}`" for c in REQUIRED_COLUMNS)}), or rename them in the file and '
                      'upload it again. If a column was renamed on purpose, the app must be updated first.')
    if len(df) == 0:
        return None, f'**`{name}` has a header but no transactions.** What to do: check the export and upload again.'
    return df, None


def show_results(run):
    """Final summary shown when the stream finishes."""
    n_total, n_scored = run['n_total'], run['n_scored']
    flagged, invalid = run['flagged'], run['invalid']
    st.markdown(f'#### Results for `{run["source"]}` (review share {run["pct"]}%, cutoff {run["cutoff"]:.3f})')
    if run['halted']:
        st.error(run['halted'])

    vol = volume_check(n_scored, len(flagged), run['pct'] / 100)
    drifted = [d for d in run['drift'] if d['psi'] > PSI_MAJOR_SHIFT]
    reliable = vol is None and not run['halted']

    summary = (f'{n_scored} of {n_total} transactions were scored; {len(flagged)} were sent to review. '
               f'{len(invalid)} could not be scored.')
    if reliable and not invalid:
        st.success('Done. ' + summary)
    elif reliable:
        st.warning('Done, with exceptions. ' + summary)
    else:
        st.error('Finished, but the result is NOT a reliable check. ' + summary)

    if invalid:
        st.warning(f'**{len(invalid)} transaction(s) could not be scored and have NOT been checked.** '
                   'They are not "ok". **What to do:** check them manually now (they are listed in the "Could not be scored" table above), '
                   'and send the list to the data team so the source records are fixed and re-submitted.')

    if vol:
        st.error(volume_message(vol, n_scored, len(flagged), run['pct']) + '\n\n' + VOLUME_ACTIONS)
    if run['drift']:
        if drifted or vol:
            st.markdown('**How the scored transactions compare with the training history** '
                        f'(PSI > {PSI_MAJOR_SHIFT} = major shift):')
            st.dataframe(pd.DataFrame(run['drift']).rename(columns={
                'input': 'Input', 'psi': 'Shift (PSI)', 'history_median': 'History median',
                'today_median': 'This batch median'}), hide_index=True)
    elif vol:
        st.caption(f'(Input-by-input comparison unavailable: `{REFERENCE_FILE}` not found.)')

    if run['answer_key'] is not None:
        st.write(run['answer_key'])


def drift_report(scored_inputs):
    if reference is None or len(scored_inputs) < MIN_ROWS_FOR_VOLUME_CHECK:
        return []
    X = pd.concat(scored_inputs, ignore_index=True)
    out = []
    for f in features:
        ref = reference['features'][f]
        x = X[f].to_numpy(dtype=float)
        back = (lambda v: np.expm1(v)) if f.startswith('log_') else (lambda v: v)
        out.append({'input': ref['label'], 'psi': round(psi(x, ref), 3),
                    'history_median': round(float(back(ref['median'])), 2),
                    'today_median': round(float(back(np.median(x))), 2)})
    return sorted(out, key=lambda d: -d['psi'])


with tab2:
    st.write('Press the button. The app receives the new transactions one at a time '
             'and scores each one as it arrives.')
    uploaded = st.file_uploader('Transactions file (optional - the demonstration file is used if empty)',
                                type='csv')
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    if st.button('Start the stream'):
        raw, err = read_stream(uploaded)
        if err:
            st.error(err)
            st.stop()
        source = uploaded.name if uploaded is not None else DEMO_FILE
        num = raw[list(INPUT_COLUMNS)].apply(pd.to_numeric, errors='coerce')

        box = st.empty()
        counts = st.empty()
        alert = st.empty()
        st.subheader('Sent to review')
        table = st.empty()
        st.subheader('Could not be scored - check manually')
        inv_table = st.empty()
        inv_table.caption('None so far.')
        flagged, invalid, scored_inputs, seen = [], [], [], set()
        halted = None
        n_total = len(raw)

        for i in range(n_total):
            tid = str(raw.at[i, 'transaction_id']).strip() if pd.notna(raw.at[i, 'transaction_id']) else ''
            values = num.iloc[i]
            problems = validate_row(values, raw.iloc[i])
            if not tid:
                problems.insert(0, 'transaction_id is missing')
            elif tid in seen:
                problems = ['Duplicate transaction_id - this transaction was already received '
                            '(not scored twice; check the feed for double-sends)']
            seen.add(tid)

            if problems:
                invalid.append({'row': i + 2, 'id': tid or '(blank)', 'problem': '; '.join(problems)})
                box.warning(f"{tid or '(no id)'}: NOT SCORED - {'; '.join(problems)}")
                inv_table.dataframe(pd.DataFrame(invalid), hide_index=True, width='stretch')
            else:
                v = values
                s = score(v['amount'], v['customer_typical_amount'], v['transactions_last_hour'],
                          v['minutes_since_previous'], v['account_age_days'])
                scored_inputs.append(build_features(v['amount'], v['customer_typical_amount'],
                                                    v['transactions_last_hour'], v['minutes_since_previous'],
                                                    v['account_age_days']))
                if s > cutoff:
                    flagged.append({'id': tid, 'amount': v['amount'], 'typical': v['customer_typical_amount'],
                                    'last_hour': int(v['transactions_last_hour']), 'score': round(s, 3)})
                    box.error(f"{tid}: ${v['amount']:.2f}  ->  REVIEW (score {s:.3f})")
                else:
                    box.info(f"{tid}: ${v['amount']:.2f}  ->  not flagged (score {s:.3f})")

            n_scored = len(scored_inputs)
            counts.write(f'Received **{i + 1}** of {n_total}.  Scored: **{n_scored}**.  '
                         f'Sent to review: **{len(flagged)}**.  Could not be scored: **{len(invalid)}**')
            if flagged:
                table.dataframe(pd.DataFrame(flagged), hide_index=True)

            vol = volume_check(n_scored, len(flagged), pct / 100)
            if vol:
                alert.error(volume_message(vol, n_scored, len(flagged), pct)
                            + ' Full details and what to do will appear when the stream finishes.')

            # circuit breaker: a feed where many rows are broken is a systemic data problem
            if i + 1 >= MIN_ROWS_FOR_INVALID_CHECK and len(invalid) / (i + 1) > MAX_INVALID_SHARE:
                halted = (f'**Stream stopped after {i + 1} of {n_total} transactions: {len(invalid)} '
                          f'({100 * len(invalid) / (i + 1):.0f}%) could not be scored.** This points to a broken '
                          'feed rather than a few bad records, and scoring the rest would give a misleading '
                          'picture. What to do: send the file to the data team to fix the export, then run it '
                          f'again. The remaining {n_total - i - 1} transactions have NOT been checked.')
                break
            time.sleep(pause)

        # if the file has an answer key, check how we did (only rows that were actually scored)
        answer_msg = None
        if 'needs_review' in raw.columns:
            key = pd.to_numeric(raw['needs_review'], errors='coerce')
            key_by_id = dict(zip(raw['transaction_id'].astype(str).str.strip(), key))
            hits = int(sum(key_by_id.get(f['id'], 0) == 1 for f in flagged))
            missed_unscored = int(sum(key_by_id.get(r['id'], 0) == 1 for r in invalid))
            answer_msg = (f'Answer key: {hits} of the {len(flagged)} flagged transactions really needed review. '
                          f'In total, {int((key == 1).sum())} transactions needed review'
                          + (f' ({missed_unscored} of them were among the transactions that could not be scored).'
                             if missed_unscored else '.'))

        if flagged:  # work the queue highest score first
            table.dataframe(pd.DataFrame(flagged).sort_values('score', ascending=False), hide_index=True)

        show_results({
            'source': source, 'pct': pct, 'cutoff': cutoff, 'n_total': n_total,
            'n_scored': len(scored_inputs), 'flagged': flagged, 'invalid': invalid,
            'halted': halted, 'drift': drift_report(scored_inputs), 'answer_key': answer_msg,
        })
