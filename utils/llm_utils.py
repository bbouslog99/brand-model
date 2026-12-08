import gc
import re
import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODELS = [ # Ordered fast/small -> slow/smart.
    'Qwen/Qwen2.5-0.5B-Instruct',
    'Qwen/Qwen2.5-1.5B-Instruct',
    'Qwen/Qwen2.5-3B-Instruct',
    'Qwen/Qwen3-4B',
]
REMOTE_CODE_REVISIONS = {
    'LiquidAI/LFM3-1.7B': '1da06bec6a819da10b54c67e5c90972b46d81871',   # reviewed 2026-11-15
}
MODEL_NM = None
MODEL = None
TOK = None

BATCH_PROMPT = (
    'You map cleaned credit-card merchant names to brands. '
    'Each numbered item is either one merchant name or a group of similar merchant names separated by " | ", '
    'followed by numbered candidate brands from a master list (or "none"). '
    'The candidates are only suggestions from a text-similarity search and are often wrong. '
    'A candidate is correct ONLY if it is the same company as the merchant - never a competitor, '
    'a similar-sounding name, or a business in the same category. '
    'For each item (one answer for a whole group): '
    'if a candidate is the same company, answer its number; '
    'if no candidate is the same company, answer with the brand name if you recognize it, otherwise 0; '
    'if the names in a group clearly belong to different brands, answer MIXED. '
    'Reply with exactly one line per item in the form `<item number>: <answer>` and nothing else.'
)

BATCH_REQUESTS_EXAMPLE = (
    '1. STARBUCKS SEATTLE WA\n\tcandidates: 1) Starbucks 2) Stanley Black & Decker 3) Subway\n'
    '2. AMZN MKTP | AMAZON PRIME | AMZ AMAZON\n\tcandidates: 1) AMD 2) Amazon 3) Amtrak\n'
    '3. TRADER JOES | TRADER JOES UK CENTER\n\tcandidates: 1) Kroger 2) Walmart 3) Aldi\n'
    '4. PART TIME PAYROLL USA\n\tcandidates: 1) Walmart 2) Paychex\n'
    '5. FRONTIER AIRLINES DENVER\n\tcandidates: none\n'
    '6. JOES TACO SHACK\n\tcandidates: 1) Taco Bell 2) Joe\'s Crab Shack\n'
    '7. CHEVRON 0042 HOUSTON\n\tcandidates: none\n'
    '8. DOMINOS PIZZA | DOMINION ENERGY\n\tcandidates: 1) Domino\'s Pizza 2) Dominion Energy 3) Dollar General'
)
BATCH_RESPONSES_EXAMPLE = '1: 1\n2: 2\n3: Trader Joe\'s\n4: 0\n5: Frontier Airlines\n6: 0\n7: Chevron\n8: MIXED'
BATCH_RESPONSE_REGEX = re.compile(r'^\s*(\d+)\s*[:.)\-]\s*(.+?)\s*$', re.M)

PROPOSE_PROMPT = 'Credit-card merchant name: "{name}"\nWhich brand or company is this? Reply with just the brand name.'
PROPOSE_MAX_WORDS = 5

'''Helper Methods for LLM Querying'''

def gpu_size_gb():
    return torch.cuda.get_device_properties(0).total_memory / 1024**3 if DEVICE == 'cuda' else 0

def unload_model():
    global MODEL_NM, MODEL, TOK
    MODEL_NM, MODEL, TOK = None, None, None
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()

def load_model(model_nm, gpu_gb=None):
    global MODEL_NM, MODEL, TOK
    if gpu_gb is None:
        gpu_gb = gpu_size_gb()
    quantize = DEVICE == 'cuda' and gpu_gb <= 8
    if model_nm != MODEL_NM or MODEL is None or TOK is None or getattr(MODEL, '_quantized', None) != quantize:
        unload_model()
        kwargs = {'torch_dtype': torch.bfloat16}
        if quantize:
            from transformers import BitsAndBytesConfig
            kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
            kwargs['device_map'] = DEVICE
        remote = {}
        if model_nm in REMOTE_CODE_REVISIONS:
            remote = {'trust_remote_code': True, 'revision': REMOTE_CODE_REVISIONS[model_nm]}
        TOK = AutoTokenizer.from_pretrained(model_nm, padding_side='left', **remote)
        if TOK.pad_token is None:
            TOK.pad_token = TOK.eos_token
        MODEL = AutoModelForCausalLM.from_pretrained(model_nm, **kwargs, **remote)
        if not quantize:
            MODEL = MODEL.to(DEVICE)
        MODEL = MODEL.eval()
        MODEL._quantized = quantize
        MODEL_NM = model_nm
    return TOK, MODEL


@torch.inference_mode()
def query_many(model_nm, conversations, max_new_tokens, gpu_gb=None):
    tok, model = load_model(model_nm, gpu_gb)
    texts = [tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False, enable_thinking=False) for c in conversations]
    inputs = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return [t.strip() for t in tok.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)]


def query_one(model_nm, messages, max_new_tokens, gpu_gb=None):
    return query_many(model_nm, [messages], max_new_tokens, gpu_gb)[0]


'''Helper Methods for Clustering'''

def top_k_brands(mrch_emb, brand_emb, k=10, chunk=65536):
    dtype = torch.float16 if DEVICE == 'cuda' else torch.float32
    B = F.normalize(torch.as_tensor(np.asarray(brand_emb), dtype=torch.float32), dim=1).to(DEVICE, dtype)
    idx = np.empty((len(mrch_emb), k), np.int32)
    sim = np.empty((len(mrch_emb), k), np.float32)
    for s in range(0, len(mrch_emb), chunk):
        M = F.normalize(torch.as_tensor(np.asarray(mrch_emb[s:s + chunk]), dtype=torch.float32), dim=1).to(DEVICE, dtype)
        v, i = (M @ B.T).topk(k, dim=1)
        idx[s:s + chunk], sim[s:s + chunk] = i.cpu().numpy(), v.float().cpu().numpy()
    return idx, sim


def knn_graph(emb, k=15, ram_gb=16, exact_max=None, chunk=2048):
    n, d = emb.shape
    if exact_max is None:
        exact_max = 10**6 if DEVICE == 'cuda' else 10**5 # Specially built for my pc with small GPU
    fits_on_device = True
    if DEVICE == 'cuda':
        free_gb = torch.cuda.mem_get_info()[0] / 1024**3
        fits_on_device = (n * d * 2 + 2 * min(chunk, n) * n * 2) / 1024**3 < 0.6 * free_gb   # fp16 vectors + score block
    
    if n <= exact_max and fits_on_device:
        return knn_graph_exact(emb, k, chunk)
    return knn_graph_approximate(emb, k, ram_gb=ram_gb)


def knn_graph_exact(emb, k=15, chunk=2048):
    dtype = torch.float16 if DEVICE == 'cuda' else torch.float32
    X = F.normalize(torch.as_tensor(np.asarray(emb), dtype=torch.float32), dim=1).to(DEVICE, dtype)
    n = X.shape[0]
    idx = np.empty((n, k), np.int32)
    sim = np.empty((n, k), np.float16)
    for s in tqdm(range(0, n, chunk), desc='kNN'):
        S = X[s:s + chunk] @ X.T
        r = torch.arange(S.shape[0], device=X.device)
        S[r, r + s] = -1  # drop self-match
        v, i = S.topk(k, dim=1)
        idx[s:s + chunk], sim[s:s + chunk] = i.cpu().numpy(), v.cpu().numpy()
    del X, S
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return idx, sim


def knn_graph_approximate(emb, k=15, nprobe=16, ram_gb=16, chunk=65536, seed=0):
    n, d = emb.shape
    nlist = int(4 * np.sqrt(n))
    use_pq = n * d * 4 / 1024**3 > ram_gb  # IVFPQ Compresses to save memory

    def load(rows):
        '''Rows of emb (slice, 1-D or 2-D index array) as unit-length float32.'''
        x = np.asarray(emb[rows], dtype=np.float32)
        flat = np.ascontiguousarray(x.reshape(-1, d))
        faiss.normalize_L2(flat)
        return flat.reshape(x.shape)

    quantizer = faiss.IndexFlatIP(d)
    if use_pq:
        m = max(m for m in range(1, d // 8 + 1) if d % m == 0)  # sub-vectors; must divide d (384 -> 48)
        index = faiss.IndexIVFPQ(quantizer, d, nlist, m, 8, faiss.METRIC_INNER_PRODUCT)
    else:
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    train_rows = np.sort(np.random.default_rng(seed).choice(n, min(n, 50 * nlist), replace=False))
    index.train(load(train_rows))
    for s in tqdm(range(0, n, chunk), desc='FAISS add'):
        index.add(load(slice(s, s + chunk)))
    index.nprobe = nprobe

    idx = np.empty((n, k), np.int32)
    sim = np.empty((n, k), np.float16)
    for s in tqdm(range(0, n, chunk), desc=f"FAISS search ({'IVFPQ' if use_pq else 'IVFFlat'})"):
        x = load(slice(s, s + chunk))
        D, I = index.search(x, k + 1)
        if use_pq:  # exact cosine for the returned neighbors, re-sorted
            D = np.einsum('id,ijd->ij', x, load(np.maximum(I, 0)))
            order = np.argsort(-D, axis=1)
            D, I = np.take_along_axis(D, order, 1), np.take_along_axis(I, order, 1)
        D[I < 0] = -1
        self_hit = I == np.arange(s, s + len(x))[:, None] # drop the self-match (usually column 0, but not guaranteed with an approximate index)
        self_hit[~self_hit.any(1), -1] = True # no self found -> drop the weakest neighbor
        keep = ~self_hit
        idx[s:s + len(x)] = I[keep].reshape(-1, k)
        sim[s:s + len(x)] = D[keep].reshape(-1, k)
    return idx, sim


def cluster_knn(idx, sim, min_sim=0.85):
    n, k = idx.shape
    keep = sim.ravel() >= min_sim
    rows = np.repeat(np.arange(n, dtype=np.int32), k)[keep]
    g = coo_matrix((np.ones(keep.sum(), np.int8), (rows, idx.ravel()[keep])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def tune_threshold(idx, sim, labels, max_batch=20, thresholds=list(x / 100 for x in range(95, 60, -5))):
    y = pd.Series(labels).reset_index(drop=True)
    lab = y.notna().to_numpy()
    rows = []
    for t in thresholds:
        c = cluster_knn(idx, sim, t)
        s = pd.DataFrame({'c': c[lab], 'y': y[lab].to_numpy()})
        majority = s.groupby(['c', 'y']).size().groupby(level=0).max().sum()
        sizes = np.bincount(c)
        rows.append({'min_sim': t, 
                     'n_clusters': len(sizes), 
                     'max_cluster_size': int(sizes.max()),
                     'clusters_of_size_1': int((sizes == 1).sum()),
                     'purity': round(majority / max(len(s), 1), 4),
                     'est_llm_prompts': -(-len(sizes) // max_batch)})  # one answer per cluster
    return pd.DataFrame(rows)


def build_cluster_items(clusters, mrch_nm_list, mrch_emb, candidate_brand_lists, candidate_sims, k_brands=5, max_names_shown=10):
    clusters = np.asarray(clusters)
    order = np.argsort(clusters, kind='stable')
    _, starts = np.unique(clusters[order], return_index=True)
    items = []
    for rows in np.split(order, starts[1:]):
        if len(rows) == 1:
            r = rows[0]
            items.append((rows, [mrch_nm_list[r]], candidate_brand_lists[r]))
            continue
        E = np.asarray(mrch_emb[rows], dtype=np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
        shown = rows[np.argsort(-(E @ E.mean(0)))[:max_names_shown]]
        score = {}
        for r in rows:
            for b, s in zip(candidate_brand_lists[r], candidate_sims[r]):
                score[b] = score.get(b, 0.0) + float(s)
        items.append((rows, [mrch_nm_list[r] for r in shown], sorted(score, key=score.get, reverse=True)[:k_brands]))
    return items


def pack_items(items, max_batch=20, max_names_per_prompt=60):
    order = sorted(range(len(items)), key=lambda i: -len(items[i][1]))
    batches, current, n_names = [], [], 0
    for i in order:
        n = len(items[i][1])
        if current and (len(current) == max_batch or n_names + n > max_names_per_prompt):
            batches.append(current)
            current, n_names = [], 0
        current.append(i)
        n_names += n
    if current:
        batches.append(current)
    return batches


'''LLM Prompt Utility Functions'''


def format_batch_request(item_nm_lists, candidate_brand_lists):
    return '\n'.join(f"{n}. {' | '.join(names)}\n\tcandidates: " + (' '.join(f"{j}) {c}"
            for j, c in enumerate(candidates, 1)) or 'none')
            for n, (names, candidates) in enumerate(zip(item_nm_lists, candidate_brand_lists), 1))


def format_batch_message(item_nm_lists, candidate_brand_lists):
    return [
        {'role': 'system', 'content': BATCH_PROMPT},
        {'role': 'user', 'content': BATCH_REQUESTS_EXAMPLE},
        {'role': 'assistant', 'content': BATCH_RESPONSES_EXAMPLE},
        {'role': 'user', 'content': format_batch_request(item_nm_lists, candidate_brand_lists)},
    ]


def parse_batch_response(text, candidate_brand_lists):
    answers = {int(k): v.strip().strip('"\'`') for k, v in BATCH_RESPONSE_REGEX.findall(text)}
    out = []
    for n, candidates in enumerate(candidate_brand_lists, 1):
        a = answers.get(n)
        if not a:
            out.append((None, 'failed'))
        elif a.isdigit():
            i = int(a)
            out.append((candidates[i - 1], 'candidate') if 1 <= i <= len(candidates) else (None, 'unknown'))
        elif a.upper() in ('UNKNOWN', 'NONE', 'N/A'):
            out.append((None, 'unknown'))
        elif a.upper() == 'MIXED':
            out.append((None, 'mixed'))
        else:
            lookup = {c.lower(): c for c in candidates}  # model wrote a candidate's name instead of its number
            out.append((lookup[a.lower()], 'candidate') if a.lower() in lookup else (a, 'proposed'))
    return out


def execute_prompts(model_nm, items, batches, parallel_prompts=8, gpu_gb=8, desc=None):
    results = [(None, 'failed')] * len(items)
    for s in tqdm(range(0, len(batches), parallel_prompts), desc=desc):
        group = batches[s:s + parallel_prompts]
        convs = [format_batch_message([items[i][1] for i in b], [items[i][2] for i in b]) for b in group]
        replies = query_many(model_nm, convs, max_new_tokens=10 * max(map(len, group)) + 16, gpu_gb=gpu_gb)
        for b, reply in zip(group, replies):
            for i, r in zip(b, parse_batch_response(reply, [items[i][2] for i in b])):
                results[i] = r
    return results


def _norm(s):
    return re.sub(r'[^A-Z0-9]', '', str(s).upper())


def _words(s):
    return re.sub(r'[^A-Z0-9 ]', '', str(s).upper().replace('&', ' ')).split()


def lexical_match(name, brand, n=3):
    m, b = _words(name), _words(brand)
    if not m or not b:
        return False
    mj, bj = ''.join(m), ''.join(b)
    if mj[:n] == bj[:n] or bj in mj or mj in bj:
        return True
    if any(x[:n] == y[:n] for x in m if len(x) >= 2 for y in b if len(y) >= 2):
        return True
    initials = ''.join(w[0] for w in b)
    return len(initials) >= 2 and any(x.startswith(initials) for x in m)


def parse_proposal(reply, mrch_nm, master_lookup):
    a = (reply or '').strip().split('\n')[0].strip().strip('"\'`*').rstrip('.').strip()
    key = _norm(a)
    if (not key or key in ('UNKNOWN', 'NONE', 'NA', '0')
            or len(a.split()) > PROPOSE_MAX_WORDS or ' is ' in f' {a.lower()} '):
        return None, 'unknown'
    if key in master_lookup:
        return master_lookup[key], 'candidate'
    if key == _norm(mrch_nm):
        return a, 'echo'
    return a, 'proposed'


def propose_brands(model_nm, item_names, brand_nm_list, parallel_prompts=64, gpu_gb=8, desc=None):
    master_lookup = {_norm(b): b for b in brand_nm_list}
    results = []
    for s in tqdm(range(0, len(item_names), parallel_prompts), desc=desc):
        chunk = item_names[s:s + parallel_prompts]
        convs = [[{'role': 'user', 'content': PROPOSE_PROMPT.format(name=nm)}] for nm in chunk]
        replies = query_many(model_nm, convs, max_new_tokens=12, gpu_gb=gpu_gb)
        results += [parse_proposal(r, nm, master_lookup) for r, nm in zip(replies, chunk)]
    return results


'''Main LLM Brand Prediction Function'''

def pred_llm(mrch_nm_list, mrch_emb, brand_nm_list, brand_emb, model_nm=MODELS[-1], gpu_gb=8, k_names=10, k_brands=5, min_sim=0.9, min_cand_sim=0.45, knn=None, max_batch=20, max_names_shown=10, max_names_per_prompt=60, parallel_prompts=8, verify_members=True, retry_missing=True, lexical_check_sim=0.6, propose_unknown=True, propose_parallel=64, mrch_ids=None):
    '''
    Pass 1: Cach cluster is one prompt item, with multiple choice of brands.
    Pass 2: Names re-asked one by one, if there is an issue above.
    Pass 3: Names still unparsed, one name per prompt.
    Pass 4: Anything still without a brand gets a free-text "which brand is this?" questio.n'''
    n = len(mrch_nm_list)
    names = list(mrch_nm_list)

    # 1. Generate Brand Candidates
    print('Generating Brand Candidates')
    brand_nms = np.asarray(brand_nm_list, dtype=object)
    candidate_idx, similarities = top_k_brands(mrch_emb, brand_emb, k=k_brands)
    top1_candidates = brand_nms[candidate_idx[:, 0]]
    keep = similarities >= min_cand_sim   # (n, k) mask: drop weak candidates before the LLM sees them
    candidate_brand_lists = [list(brand_nms[row[m]]) for row, m in zip(candidate_idx, keep)]
    candidate_sims = [s[m] for s, m in zip(similarities, keep)]
    print(f'  {(~keep[:, 0]).mean():.1%} of names have no candidate >= {min_cand_sim}')

    # 2. Generate Clusters, if not provided
    print('Generating Merchant Clusters')
    idx, sim = knn if knn is not None else knn_graph(mrch_emb, k=k_names)
    clusters = cluster_knn(idx, sim, min_sim)
    cluster_size = np.bincount(clusters)[clusters]

    brand, source, mode = [None] * n, ['failed'] * n, [None] * n
    def name_items(rows):
        return [(np.array([r]), [names[r]], candidate_brand_lists[r]) for r in rows]

    # 3. Pass 1: one answer per cluster, copied to its members
    items = build_cluster_items(clusters, names, mrch_emb, candidate_brand_lists, candidate_sims, k_brands, max_names_shown)
    batches = pack_items(items, max_batch, max_names_per_prompt)
    print(f'Pass 1: {n:,} names -> {len(items):,} cluster items -> {len(batches):,} prompts')
    central_name = {clusters[rows[0]]: shown[0] for rows, shown, _ in items}   # shown names are most-central first
    redo = []
    for (rows, _, _), (b, src) in zip(items, execute_prompts(model_nm, items, batches, parallel_prompts, gpu_gb, 'Pass 1 (clusters)')):
        if len(rows) > 1 and src in ('mixed', 'failed'):
            redo += rows.tolist()
            continue
        for r in rows:
            if verify_members and len(rows) > 1 and src == 'candidate' and b not in candidate_brand_lists[r]:
                redo.append(r)
                continue
            brand[r], source[r], mode[r] = b, ('failed' if src == 'mixed' else src), 'cluster'

    # 4. Pass 2: names from mixed / unparsed / disagreeing clusters, one answer per name
    if redo:
        items = name_items(redo)
        batches = pack_items(items, max_batch, max_names_per_prompt)
        print(f'Pass 2: {len(redo):,} names re-asked individually -> {len(batches):,} prompts')
        for (rows, _, _), (b, src) in zip(items, execute_prompts(model_nm, items, batches, parallel_prompts, gpu_gb, 'Pass 2 (names)')):
            r = rows[0]
            brand[r], source[r], mode[r] = b, ('failed' if src == 'mixed' else src), 'name'

    # 5. Pass 3: retry names the parser could not recover, one name per prompt
    failed = [r for r in range(n) if source[r] == 'failed']
    if retry_missing and failed:
        items = name_items(failed)
        print(f'Pass 3: retrying {len(failed):,} unparsed names one per prompt')
        for (rows, _, _), (b, src) in zip(items, execute_prompts(model_nm, items, [[i] for i in range(len(items))],
                                                                 parallel_prompts * 4, gpu_gb, 'Pass 3 (retries)')):
            r = rows[0]
            brand[r], source[r], mode[r] = b, ('failed' if src == 'mixed' else src), 'retry'

    # 5b. Lexical guardrail: withdraw low-similarity candidate picks that share nothing with the name
    if lexical_check_sim is not None:
        withdrawn = 0
        for r in range(n):
            if source[r] != 'candidate':
                continue
            sims = dict(zip(candidate_brand_lists[r], candidate_sims[r]))
            if sims.get(brand[r], 0.0) < lexical_check_sim and not lexical_match(names[r], brand[r]):
                brand[r], source[r] = None, 'unknown'
                withdrawn += 1
        print(f'Lexical check: withdrew {withdrawn:,} low-similarity candidate picks -> pass 4')

    # 6. Pass 4: free-text proposal for everything still without a brand
    todo = [r for r in range(n) if brand[r] is None]
    if propose_unknown and todo:
        groups = {}   # question name -> rows that get its answer
        for r in todo:
            whole_cluster = mode[r] == 'cluster' and cluster_size[r] > 1
            key = ('c', clusters[r]) if whole_cluster else ('r', r)
            groups.setdefault(key, (central_name[clusters[r]] if whole_cluster else names[r], []))[1].append(r)
        groups = list(groups.values())
        print(f'Pass 4: {len(todo):,} names without a brand -> {len(groups):,} free-text questions')
        answers = propose_brands(model_nm, [q for q, _ in groups], brand_nm_list, propose_parallel, gpu_gb, 'Pass 4 (propose)')
        for (_, rows), (b, src) in zip(groups, answers):
            for r in rows:
                brand[r], source[r], mode[r] = b, src, 'propose'

    # 7. Assemble Output DataFrame
    print('Assembling Output DataFrame')
    out_df = pd.DataFrame({
        'mrch_nm': names,
        'cluster': clusters,
        'cluster_size': cluster_size,
        'llm_brand': brand,
        'llm_source': source,
        'llm_mode': mode,
        'top1_candidate': top1_candidates,
        'top1_sim': similarities[:, 0],
    })
    if mrch_ids is not None:
        out_df.insert(0, 'id', list(mrch_ids))
    return out_df
