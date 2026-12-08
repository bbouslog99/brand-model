import os
import html
from datetime import datetime

import pandas as pd
import ipywidgets as w
from IPython.display import display

LABEL_COLS = ['clean_mrch_nm', 'label', 'labeled_at']


def load_labels(path):
    if not os.path.exists(path):
        return pd.DataFrame(columns=LABEL_COLS)
    labels = pd.read_csv(path, dtype=str, keep_default_na=False)   # keep names like 'NA' as text
    return labels.drop_duplicates('clean_mrch_nm', keep='last')


def apply_labels(pred_df, path):
    labels = load_labels(path)
    labels = labels[labels['label'] != '']
    manual = pred_df['clean_mrch_nm'].map(labels.set_index('clean_mrch_nm')['label'])
    fill = (pred_df['brand'].isna() | (pred_df['brand'] == '')) & manual.notna()
    pred_df.loc[fill, 'brand'] = manual[fill]
    print(f'Manual labels: filled {fill.sum():,} missing brands')
    return pred_df


def review(pred_df, tran_df, preds, path, brands, n_raw=5):
    rows = load_labels(path).to_dict('records')
    no_brand = pred_df['brand'].isna() | (pred_df['brand'] == '')
    done = {r['clean_mrch_nm'] for r in rows}
    queue = pred_df.loc[no_brand & ~pred_df['clean_mrch_nm'].isin(done), ['clean_id', 'clean_mrch_nm']]

    tran = tran_df[tran_df['clean_id'].isin(queue['clean_id'])]
    queue = queue.assign(n=queue['clean_id'].map(tran.groupby('clean_id').size()).fillna(0).astype(int))
    queue = queue.sort_values('n', ascending=False).reset_index(drop=True)
    sources = tran.groupby('clean_id')['source'].unique()
    raw = tran.groupby(['clean_id', 'raw_mrch_nm']).size().rename('n').reset_index().sort_values('n', ascending=False)
    raw = {cid: g for cid, g in raw.groupby('clean_id', sort=False)}
    sugg = pd.DataFrame({step: df.set_index('clean_id')['pred_brand'] for step, df in preds.items()}).reindex(queue['clean_id'])

    state = {'pos': 0, 'history': []}   # history: True = label written, False = skipped

    status = w.HTML()
    card = w.HTML()
    sugg_box = w.VBox()
    new_label = w.Combobox(options=sorted({str(b) for b in brands}), placeholder='New label (any text)', ensure_option=False, layout=w.Layout(width='360px'))
    save_btn = w.Button(description='Save label', button_style='primary')
    na_btn = w.Button(description='Keep NA')
    skip_btn = w.Button(description='Skip')
    back_btn = w.Button(description='Back')

    def write():
        pd.DataFrame(rows, columns=LABEL_COLS).to_csv(path, index=False)

    def decide(label):
        rows.append({'clean_mrch_nm': queue.loc[state['pos'], 'clean_mrch_nm'], 'label': label,
                     'labeled_at': datetime.now().isoformat(timespec='seconds')})
        write()
        state['history'].append(True)
        state['pos'] += 1
        render()

    def skip(_):
        state['history'].append(False)
        state['pos'] += 1
        render()

    def back(_):
        if not state['history']:
            return
        if state['history'].pop():
            rows.pop()
            write()
        state['pos'] -= 1
        render()

    def save(_):
        label = new_label.value.strip()
        if label:
            new_label.value = ''
            decide(label)

    def render():
        pos = state['pos']
        status.value = f'<b>{min(pos + 1, len(queue)):,} of {len(queue):,}</b> unlabeled names &middot; {sum(state["history"]):,} labeled this session'
        if pos >= len(queue):
            card.value = '<h3>All names reviewed</h3>'
            sugg_box.children = ()
            return

        r = queue.loc[pos]
        cid = r['clean_id']
        src = ', '.join(sorted(str(s) for s in sources.get(cid, [])))
        g = raw.get(cid, pd.DataFrame(columns=['raw_mrch_nm', 'n']))
        raw_rows = ''.join(f'<tr><td style="padding-right:16px;font-family:monospace">{html.escape(str(nm))}</td><td style="text-align:right">{n:,}</td></tr>'
                           for nm, n in zip(g['raw_mrch_nm'].head(n_raw), g['n'].head(n_raw)))
        more = f'<div style="color:gray">+ {len(g) - n_raw:,} more variants</div>' if len(g) > n_raw else ''
        card.value = (f'<h3 style="margin-bottom:2px">{html.escape(str(r["clean_mrch_nm"]))}</h3>'
                      f'<div style="color:gray">{r["n"]:,} transactions &middot; {html.escape(src)}</div>'
                      f'<table style="margin-top:8px">{raw_rows}</table>{more}')

        by_brand = {}
        for step, brand in sugg.loc[cid].dropna().items():
            if brand != '':
                by_brand.setdefault(brand, []).append(step)
        buttons = []
        for brand, steps in sorted(by_brand.items(), key=lambda kv: -len(kv[1])):
            b = w.Button(description=f'{brand}  ({", ".join(steps)})', tooltip=brand, layout=w.Layout(width='auto'))
            b.on_click(lambda _, brand=brand: decide(brand))
            buttons.append(b)
        sugg_box.children = buttons or [w.HTML('<i>No step predicted a brand</i>')]

    save_btn.on_click(save)
    na_btn.on_click(lambda _: decide(''))
    skip_btn.on_click(skip)
    back_btn.on_click(back)

    render()
    display(w.VBox([status, card, w.HTML('<b>Suggestions</b>'), sugg_box,
                    w.HBox([new_label, save_btn]), w.HBox([na_btn, skip_btn, back_btn])]))
