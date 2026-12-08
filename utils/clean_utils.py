import re
import unicodedata

'''Global Variables for Cleansing'''

# Common PSP tags and their mappings
psp_tag_map = {
    'SQ': 'SQUARE', 'SQU': 'SQUARE', 'SQUARE': 'SQUARE',
    'TST': 'TOAST', 'TOAST': 'TOAST',
    'PP': 'PAYPAL', 'PAYPAL': 'PAYPAL', 'PYPL': 'PAYPAL',
    'ST': 'STRIPE', 'STRIPE': 'STRIPE',
    'FB': 'FACEBOOK', 'META': 'FACEBOOK', 'FACEBK': 'FACEBOOK',
    'SP': 'SHOPIFY', 'SHOPIFY': 'SHOPIFY',
    'WP': 'WEPAY', 'WPY': 'WEPAY',
    'IN': 'INTUIT', 'INTUIT': 'INTUIT',
    'CKO': 'CHECKOUT', 'BT': 'BRAINTREE', 'CLV': 'CLOVER',
    'APL': 'APPLE', 'APPLE PAY': 'APPLE',
    'GOOGLE': 'GOOGLE', 'GOOGLE PAY': 'GOOGLE', 'GPAY': 'GOOGLE',
    'DD': 'DOORDASH', 'DOORDASH': 'DOORDASH',
    'UBER': 'UBER', 'UBER EATS': 'UBER', 'UBEREATS': 'UBER',
    'GRUBHUB': 'GRUBHUB', 'GH': 'GRUBHUB',
    'POSTMATES': 'POSTMATES', 'INSTACART': 'INSTACART',
    'IZ': 'IZETTLE', 'ZETTLE': 'IZETTLE', 'SUMUP': 'SUMUP', 'CLKBANK': 'CLICKBANK',
    'EB': 'EVENTBRITE', 'PYMT': 'PAYMENT',
}
psp_regex = '|'.join(sorted((re.escape(t).replace(r'\ ', r'\s*') for t in psp_tag_map), key=len, reverse=True))
psp_regex = re.compile(rf'^\s*({psp_regex})\s*\*+\s*') # the '*' is what makes it a tag, not a word
psp_regex_edge = re.compile(r'^(?:EATS|DOORDASH|UBER\s*EATS)\b[\s*]*') # handles edgcases like 'UBER *EATS X', 'DD *DOORDASH X'

# Stopwords common for legal business names
legal_stopwords = {'LLC', 'INC', 'INCORPORATED', 'CORP', 'CORPORATION', 'CO', 'LTD', 'LIMITED', 'PLC', 'LP', 'LLP', 'PLLC', 'PC', 'COMPANY', 'THE', 'AND'}
# Stopwords common for trailing parts of business names
trailing_stopwords = {'US', 'USA', 'NA', 'GROUP', 'HOLDINGS', 'HLDGS', 'ENTERPRISES', 'INTL', 'INTERNATIONAL', 'WORLDWIDE', 'UK', 'GB'}
# Stopwords common for descriptor parts of business names
descriptor_stopwords = {'POS', 'PURCHASE', 'PURCH', 'DEBIT', 'PMT', 'PYMT', 'PAYMENT', 'PAYMT', 'AUTOPAY', 'RECURRING', 'ONLINE', 'ORDER', 'BILL', 'BILLPAY', 'CHECKCARD', 'TXN'} # Useful for Hugging Face data
noise_suffix_phrases = sorted({
    'USA', 'UK', 'INDIA', 'AUSTRALIA', 'CANADA',                                                    # country
    'STORE', 'ONLINE', 'CENTER', 'BRANCH', 'STATION', 'MALL', 'STRIP MALL', 'SHOPPING CENTER',      # location
    'BUSINESS DISTRICT', 'DOWNTOWN', 'CAMPUS', 'HOSPITAL', 'RESIDENTIAL', 'AIRPORT',
    'LUNCH TIME', 'DINNER TIME', 'RUSH HOUR', 'AFTERNOON', 'NIGHT', 'HOLIDAY', 'EVENING', 'MORNING', # time
    'WEEKDAY', 'WEEKEND',
    'BANK TRANSFER', 'DIGITAL WALLET', 'ACH', 'MOBILE', 'APP', 'CASH', 'CONTACTLESS', 'WIRE', 'CARD', # channel
}, key=len, reverse=True)

# Look-alike characters
homoglyphs = str.maketrans({
    '‘': "'", '’': "'", '´': "'", '`': "'", '“': '"', '”': '"',
    '–': '-', '—': '-', '·': '.', ' ': ' ', '™': ' ', '®': ' ',
    '©': ' ', '€': ' ', '°': ' ', '�': '', 'Ø': 'O', 'ø': 'o',
    'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 'у': 'y',
    'х': 'x', 'і': 'i', 'б': 'b', 'А': 'A', 'В': 'B', 'Е': 'E',
    'К': 'K', 'М': 'M', 'Н': 'H', 'О': 'O', 'Р': 'P', 'С': 'C',
    'Т': 'T', 'Х': 'X', 'И': 'N',
})

url_prefix_regex = re.compile(r'\b(?:HTTPS?://)?WWW\.')
url_postfixes = [
    # generic
    'COM', 'NET', 'ORG', 'INFO', 'BIZ', 'EDU', 'GOV', 'MIL', 'INT',
    # popular newer endings used by merchants
    'IO', 'AI', 'CO', 'ME', 'TV', 'LY', 'GG', 'XYZ',
    # country codes (two-part forms are matched before their single-part endings)
    'CO.UK', 'ORG.UK', 'COM.AU', 'COM.MX', 'COM.BR', 'CO.JP', 'CO.NZ', 'CO.IN',
    'UK', 'US', 'CA', 'AU', 'DE', 'FR', 'ES', 'IT', 'NL', 'IE', 'JP', 'CN', 'MX', 'BR', 'NZ', 'SE', 'CH', 'EU'
]
url_postfix_regex = re.compile(r'\.(?:' + '|'.join(sorted((re.escape(t) for t in url_postfixes), key=len, reverse=True)) + r')\b')

leet = str.maketrans('013457', 'OIEAST')      # 0→O, 1→I, 3→E, 4→A, 5→S, 7→T
leet_regex = re.compile(r'(?<=[A-Z])[013457]+(?=[A-Z])|\b0+(?=[A-Z]{2})')
acronym_regex = re.compile(r'(?<![A-Z])(?:[A-Z]\.){2,}[A-Z]?(?![A-Z])')     # J.P. / U.S. / M.A.C -> JP / US / MAC
noise_chars = r'#@$%^~!?=<>\[\]{}()"|\\'
noise_in_word_regex = re.compile(rf'(?<=[A-Z])[{noise_chars}]+(?=[A-Z])')   # TA#RGET -> TARGET
non_alnum_regex = re.compile(r'[^A-Z0-9 ]+')                                # HOME.DEPOT -> HOME DEPOT
possessive_s_regex = re.compile(r'\b([A-Z]*[A-RT-Z]) S\b')                  # MCDONALD S -> MCDONALDS
star_ref_regex = re.compile(r'\*\s*[A-Z0-9]*\d[A-Z0-9]*\s*$')               # AMAZON.CO.UK*M7959 -> AMAZON.CO.UK
glued_digits_regex = re.compile(r'\b([A-Z]{3,})(\d{2,})\b')                 # TRADERJOES600 -> TRADERJOES 600
store_number_regex = re.compile(r'(?:\b(?<!-)(?:STORE|STR|STE|NO|NUM|NBR|LOC|UNIT|LOCATION)\s*[#.:\-]?\s*|#+\s*|(?<![A-Z0-9])[A-Z]-?)\d{2,}\b')


'''Helper Functions'''

def clean_unicode(x):
    x = unicodedata.normalize('NFKD', x.translate(homoglyphs))
    return x.encode('ascii', 'ignore').decode('ascii').strip()


def clean_psp(x):
    m = psp_regex.match(x)
    if not m:
        return None, x
    tag = re.sub(r'\s+', ' ', m.group(1)).strip()
    psp = psp_tag_map.get(tag) or psp_tag_map.get(tag.replace(' ', ''))
    return psp, psp_regex_edge.sub('', x[m.end():]).strip()


def clean_urls(x):
    return url_postfix_regex.sub(' ', url_prefix_regex.sub(' ', x)).strip()


def clean_store_numbers(x, protected=frozenset()):
    x = star_ref_regex.sub(' ', x)
    x = store_number_regex.sub(' ', x)
    x = glued_digits_regex.sub(r'\1 \2', x)
    toks = x.split()
    keep = []
    for i, t in enumerate(toks):
        if t.isdigit():
            prev_t = toks[i - 1] if i > 0 else ''
            next_t = toks[i + 1] if i + 1 < len(toks) else ''
            if (prev_t, t) not in protected and (t, next_t) not in protected:
                continue
        keep.append(t)
    return ' '.join(keep).strip()


def clean_special_characters(x):
    x = acronym_regex.sub(lambda m: m.group(0).replace('.', ''), x)
    x = re.sub(r"(?<=[A-Z0-9])&(?=[A-Z0-9])|'", '', x)
    x = noise_in_word_regex.sub('', x)
    x = non_alnum_regex.sub(' ', x)
    x = possessive_s_regex.sub(r'\1S', x)
    return re.sub(r'\s+', ' ', x).strip()


def clean_leetspeak(x, protected=frozenset()):
    return ' '.join(t if t in protected or t.isdigit() else leet_regex.sub(lambda m: m.group(0).translate(leet), t) for t in x.split()).strip()


def clean_stopwords(x, descriptors=True):
    drop = legal_stopwords | descriptor_stopwords if descriptors else legal_stopwords
    kept = [t for t in x.split() if t not in drop]
    while len(kept) > 1 and kept[-1] in trailing_stopwords:
        kept.pop()
    return (' '.join(kept) if kept else x).strip()


def clean_noise_suffix(x):
    words = str(x).split()
    stripped = True
    while stripped:
        stripped = False
        for p in noise_suffix_phrases:
            k = p.count(' ') + 1
            if len(words) > k and ' '.join(words[-k:]) == p:
                del words[-k:]
                stripped = True
                break
    return ' '.join(words)


def get_digit_brands(brand_names):
    out = set()
    for b in brand_names:
        toks = clean_special_characters(clean_unicode(b).upper()).split()
        if any(ch.isdigit() for ch in ''.join(toks)):
            out.add(''.join(toks))
            out.update(t for t in toks if any(ch.isdigit() for ch in t))
            out.update((a, c) for a, c in zip(toks, toks[1:]) if a.isdigit() or c.isdigit())
    return frozenset(out)


'''Final Cleansing Functions'''

def clean_mrch(x, protected=frozenset(), descriptors=True):
    if not isinstance(x, str):
        return '', None
    x = clean_unicode(x).upper().replace("'", '')
    x = noise_in_word_regex.sub('', x)
    psp, x = clean_psp(x)
    x = clean_urls(x)
    before_numbers = x
    x = clean_store_numbers(x, protected)                              # needs symbols intact
    x = clean_special_characters(x)
    x = clean_leetspeak(x, protected)
    x = clean_store_numbers(x, protected)                              # second pass
    x = clean_stopwords(x, descriptors)
    x = clean_noise_suffix(x)
    if not x and psp:
        x = psp
    if not x:                                                          # name was only a number
        x = clean_special_characters(before_numbers)
    return x, psp


def clean_brand(x):
    if not isinstance(x, str) or not x:
        return ''
    x = clean_urls(clean_unicode(x).upper())
    x = re.sub(r'\s*\(.*?\)', ''    , x)          # 'PRUDENTIAL (US)' -> 'PRUDENTIAL'
    return clean_stopwords(clean_special_characters(x), descriptors=False)