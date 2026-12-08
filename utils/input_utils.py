import os
import re
import pdfplumber
import pandas as pd
import urllib.request
from tqdm import tqdm


'''Brand Input Utilities'''

bf_years = list(range(2023, 2026+1))
bf_base_url = 'https://static.brandirectory.com/reports/brand-finance-us-500-${year}-preview.pdf'
bf_brand_alias = {
    # case, punctuation or PDF typos
    'accenture': 'Accenture',
    'JP Morgan': 'J.P. Morgan',
    'Tiffany & Co': 'Tiffany & Co.',
    'Blackrock': 'BlackRock',
    'Prudential (U.SS).)': 'Prudential (US)',
    'Baker hughes': 'Baker Hughes',
    'Parker Hannifin': 'Parker-Hannifin',
    'MAC': 'M.A.C',
    'BeneFit': 'Benefit',
    'NEXTera ENERGY': 'NextEra Energy',
    'nielsen': 'Nielsen',
    'Marriot': 'Marriott',
    'DOMINION': 'Dominion Energy',
    # longer / shorter forms of the same name
    'Dunkin\' Donuts': 'Dunkin',
    'Dunkin\'': 'Dunkin',
    'Hershey': 'Hershey\'s',
    'Micron Technology': 'Micron',
    'Seagate Technology': 'Seagate',
    'KLA Corporation': 'KLA',
    'IBM Group': 'IBM',
    'Hilton Hotels & Resorts': 'Hilton',
    'Fidelity Investments': 'Fidelity',
    'Franklin Templeton Investments': 'Franklin Templeton',
    'Dunlop Group': 'Dunlop',
    'BNY Mellon': 'BNY',
    'Aecom Technology': 'Aecom',
    'Regions Financial Corporation': 'Regions',
    'McKinsey & Co': 'McKinsey',
    'Bloomberg L.P.': 'Bloomberg',
}

def load_bf_brands(year, data_dir):
    pdf_url = bf_base_url.replace('${year}', str(year))
    pdf_path = data_dir / pdf_url.split('/')[-1]
    if not pdf_path.exists():
        urllib.request.urlretrieve(pdf_url, pdf_path)

    cur, prev = str(year), str(int(year) - 1)
    header_cols = ['rank_' + cur, 'rank_' + prev, 'brand', 'sector', 'brand_value_' + cur,
                   'brand_value_change', 'brand_value_' + prev, 'brand_rating', 'brand_rating_' + prev]

    def undouble(s):  # bold digits are sometimes rendered twice, e.g. '449944' -> '494'
        return s[::2] if len(s) > 3 and len(s) % 2 == 0 and s[::2] == s[1::2] else s

    def group_lines(words):  # group words into rows by vertical midpoint (the arrow icon sits ~2pt higher)
        lines = []
        for w in sorted(words, key=lambda w: (w['top'] + w['bottom']) / 2):
            mid = (w['top'] + w['bottom']) / 2
            if lines and mid - lines[-1][0] < 4:
                lines[-1][1].append(w)
            else:
                lines.append([mid, [w]])
        return [sorted(line, key=lambda w: w['x0']) for _, line in lines]

    rows = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            if 'Brand Value Ranking' not in (page.extract_text() or ''):
                continue
            page = page.dedupe_chars()
            lines = group_lines(page.extract_words())

            header = next((l for l in lines if [w['text'] for w in l][:2] == ['Rank', 'Rank']
                           and l[-1]['text'] == 'Rating'), None)
            if header is None or len(header) not in (8, 9):
                continue  # e.g. the contents page, which mentions the title but has no table
            starts = [w['x0'] - 3 for w in header]
            cols = [(header_cols[i], starts[i], starts[i + 1] if i + 1 < len(starts) else page.width)
                    for i in range(len(starts))]
            brand_x = header[2]['x0']
            cols[1] = (cols[1][0], cols[1][1], brand_x - 22)
            cols.insert(2, ('movement', brand_x - 22, brand_x - 3))

            for line in lines:
                rec = {c: [] for c, _, _ in cols}
                for w in line:
                    for c, lo, hi in cols:
                        if lo <= w['x0'] < hi:
                            rec[c].append(undouble(w['text']) if c.startswith('rank') else w['text'])
                            break
                rec = {c: ' '.join(v) for c, v in rec.items()}
                if re.fullmatch(r'\d{1,3}', rec['rank_' + cur]) and rec['brand']:
                    rows.append(rec)

    df = pd.DataFrame(rows)
    num = lambda s: pd.to_numeric(s.str.replace(r'[$,]', '', regex=True).replace('-', None), errors='coerce')
    df['rank_' + cur] = df['rank_' + cur].astype(int)
    df['rank_' + prev] = num(df['rank_' + prev]).astype('Int64')      # NA for brands new to the ranking
    df['movement'] = df['movement'].map({'0': 'same', '1': 'down', '2': 'up', '3': 'new'})
    df['brand_value_' + cur] = num(df['brand_value_' + cur])          # USD millions
    df['brand_value_' + prev] = num(df['brand_value_' + prev])        # USD millions
    df['brand_value_change'] = num(df['brand_value_change'].str.rstrip('%')) / 100
    for c in ['brand_rating', 'brand_rating_' + prev]:                # last year's rating only in some years
        if c in df:
            df[c] = df[c].replace({'-': None, '': None})              # None where locked or not rated
    df = df.sort_values('rank_' + cur).reset_index(drop=True)

    assert len(df) == 500 and (df['rank_' + cur].values == range(1, 501)).all()

    return df


def load_brand(data_dir):
    in_brand_path = data_dir / 'in_brand_raw.csv'

    if not os.path.exists(in_brand_path):
        in_brand_df = pd.DataFrame(columns=['year','brand', 'sector', 'rank'])
        for year in tqdm(bf_years):
            brands_df = load_bf_brands(year, data_dir)
            brands_df['year'] = [year] * len(brands_df)
            brands_df['rank'] = brands_df['rank_' + str(year)]
            in_brand_df = pd.concat([in_brand_df, brands_df[['year', 'brand', 'sector', 'rank']]], ignore_index=True)

        # Merge spelling variants / renames of the same brand (see BRAND_ALIASES)
        in_brand_df['brand'] = in_brand_df['brand'].replace(bf_brand_alias)

        in_brand_df = (
            in_brand_df.sort_values('year', kind='stable')
            .groupby('brand', as_index=False, sort=False)
            .agg(
                sector=('sector', lambda values: values.iloc[-1]),
                rank=('rank', 'mean'),
            )
        )
        in_brand_df = in_brand_df.sort_values('rank', kind='stable').reset_index(drop=True)
        in_brand_df.to_csv(in_brand_path, index=False)

    in_brand_df = pd.read_csv(in_brand_path)
    return in_brand_df


'''Merchant Input Utilities'''

tran_cols = ['source', 'mrch_nm', 'category', 'country']

def load_mrch(data_dir, source):
    if source == 'mendeley':
        men_raw_path = data_dir / 'laramee26openBankTransactionData.xlsx'
        men_in_path = data_dir / 'in_tran_men.csv'

        if not os.path.exists(men_in_path):
            men_df = pd.read_excel(men_raw_path)
            men_df['source'] = [source] * len(men_df)
            men_df = men_df[['source', 'Transaction Description', 'Category', 'Location Country']]
            men_df.columns = tran_cols
            men_df.to_csv(men_in_path, index=False)

        return pd.read_csv(men_in_path)
    elif source == 'hugging_face':
        hf_raw_path = data_dir / 'hugging-face-transaction-categorization.parquet'
        hf_in_path = data_dir / 'in_tran_hf.csv'

        if not os.path.exists(hf_in_path):
            hf_df = pd.read_parquet(hf_raw_path)
            hf_df['source'] = [source] * len(hf_df)
            hf_df = hf_df[['source', 'transaction_description', 'category', 'country']]
            hf_df.columns = tran_cols
            hf_df.to_csv(hf_in_path, index=False)

        return pd.read_csv(hf_in_path)
    elif source == 'synthetic_claude':
        syn_raw_path = data_dir / 'synthetic-transaction-data.csv'
        syn_in_path = data_dir / 'in_tran_syn.csv'

        if not os.path.exists(syn_in_path):
            syn_df = pd.read_csv(syn_raw_path)
            syn_df['source'] = [source] * len(syn_df)
            syn_df = syn_df[['source', 'merchant_name', 'merchant_category', 'country', 'brand']]
            syn_df.columns = tran_cols + ['brand']
            syn_df.to_csv(syn_in_path, index=False)

        return pd.read_csv(syn_in_path)
    elif source == 'all':
        all_in_path = data_dir / 'in_tran_raw.csv'

        if not os.path.exists(all_in_path):
            men_df = load_mrch(data_dir, 'mendeley')
            hf_df = load_mrch(data_dir, 'hugging_face')
            syn_df = load_mrch(data_dir, 'synthetic_claude')
            all_df = pd.concat([men_df, hf_df, syn_df], ignore_index=True)
            all_df.to_csv(all_in_path, index=False)
            
        return pd.read_csv(all_in_path)
