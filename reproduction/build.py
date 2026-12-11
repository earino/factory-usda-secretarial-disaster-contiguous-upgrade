from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote
import hashlib
import re
import zipfile

import pandas as pd
from bs4 import BeautifulSoup

from source_io import fetch

PAGE_URL = 'https://www.fsa.usda.gov/resources/disaster-assistance-program/disaster-designation-information'
PAGE_NAME = 'fsa_disaster_designation_information.html'
REQUIRED_YEARS = [2015, 2016, 2017, 2018, 2020, 2022]
TRAIN_YEARS = {2015, 2016, 2017, 2018}
EVAL_YEARS = {2020}
HOLDOUT_YEARS = {2022}
HAZARDS = ['hazard_drought', 'hazard_flood', 'hazard_freeze', 'hazard_fire', 'hazard_heat']
TARGET = 'primary_upgrade'
ID_COL = 'record_id'
TIME_COL = 'crop_year_start'
EVENT_KEY = 'approval_date'
FEATURES = ['state', 'approval_month', 'approval_day_of_year', 'hazard_drought', 'hazard_flood', 'hazard_freeze', 'hazard_fire', 'hazard_heat', 'fast_track', 'state_designations_to_date', 'state_primary_counties_to_date']
CARRY = ['approval_date', 'county', 'designation_number']
OUTPUT_COLUMNS = [ID_COL, TIME_COL, TARGET] + FEATURES + CARRY
CROP_YEAR_CANDIDATES = ('CROP DISASTER YEAR', 'CALENDAR DISASTER YEAR', 'CROP YEAR', 'DISASTER YEAR', 'CROP DISASTER YR', 'CALENDAR DISASTER YR')
MAX_CANDIDATES_PER_YEAR = 3
MAX_SHEET_HEAD_SCANS = 6


def _truncate(msg, limit=4000):
    return str(msg)[:limit]


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_text(v):
    if pd.isna(v):
        return ''
    text = str(v).replace(chr(0xFEFF), '')
    return ' '.join(text.strip().split())


def _norm_key(v):
    text = _clean_text(v).upper()
    return ' '.join(''.join([ch if ch.isalnum() else ' ' for ch in text]).split())


def _fail(check, observed, expected, member='', headers=None, missing=None):
    parts = ['Source check failed for ' + str(check), 'observed ' + str(observed), 'expected ' + str(expected)]
    if member:
        parts.append('selected archive member ' + str(member))
    if headers is not None:
        parts.append('observed headers ' + str(list(headers)))
    if missing:
        parts.append('missing names ' + str(list(missing)))
    raise AssertionError(_truncate('; '.join(parts)))


def _pick(columns, exact=(), all_terms=(), exclude=(), member='', headers=None):
    norm = {}
    for c in columns:
        norm[c] = _norm_key(c)
    for key in exact:
        wanted = _norm_key(key)
        matches = [c for c in columns if norm[c] == wanted]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            _fail('source column selection', 'several columns match the exact field name ' + str(key) + ' as ' + str(matches), 'exactly one column for each required field', member=member, headers=headers)
    if not all_terms:
        return None
    matches = []
    for c in columns:
        n = norm[c]
        if all(t in n for t in all_terms) and not any(t in n for t in exclude):
            matches.append(c)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        _fail('source column selection', 'several columns match the required terms ' + str(all_terms) + ' as ' + str(matches), 'exactly one column for each required field', member=member, headers=headers)
    return None


def _resolve_crop_year(cols, member, headers):
    for cand in CROP_YEAR_CANDIDATES:
        got = _pick(cols, exact=(cand,), member=member, headers=headers)
        if got is not None:
            return got
    cands = []
    for c in cols:
        n = _norm_key(c)
        if 'YEAR' in n and any(t in n for t in ('CROP', 'CALENDAR', 'DISASTER')):
            cands.append(c)
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        _fail('crop year column selection', 'several columns carry a crop, calendar or disaster year term as ' + str(cands), 'exactly one crop or calendar disaster year column', member=member, headers=headers)
    return None


def _resolve_columns(df, member, headers):
    cols = list(df.columns)
    mapping = {}
    mapping['fips'] = _pick(cols, exact=('FIPS', 'FIPS CODE', 'COUNTY FIPS', 'FIPS5', 'FIPS NO', 'FIPS NUMBER', 'FIPS ID'), all_terms=('FIPS',), exclude=('STATE',), member=member, headers=headers)
    mapping['county'] = _pick(cols, exact=('COUNTY', 'COUNTY NAME', 'COUNTYNAME'), all_terms=('COUNTY',), exclude=('FIPS', 'CODE'), member=member, headers=headers)
    mapping['state'] = _pick(cols, exact=('STATE', 'STATE NAME', 'STATE ABBREVIATION'), all_terms=('STATE',), exclude=('DESIGNATION', 'FIPS', 'CODE'), member=member, headers=headers)
    mapping['designation_code'] = _pick(cols, exact=('DESIGNATION CODE', 'DESIGNATION TYPE CODE', 'DESIGNATIONCODE'), all_terms=('DESIGNATION', 'CODE'), exclude=('NUMBER',), member=member, headers=headers)
    mapping['designation_number'] = _pick(cols, exact=('DESIGNATION NUMBER', 'DESIGNATION NO', 'DESIGNATION #', 'DESIGNATIONNUMBER'), all_terms=('DESIGNATION', 'NUMBER'), member=member, headers=headers)
    mapping['approval_date'] = _pick(cols, exact=('APPROVAL DATE', 'APPROVALDATE', 'DATE OF APPROVAL'), all_terms=('APPROVAL', 'DATE'), member=member, headers=headers)
    mapping['description'] = _pick(cols, exact=('DESCRIPTION', 'DESCRIPTION OF DISASTER', 'DISASTER DESCRIPTION'), all_terms=('DESCRIPTION',), member=member, headers=headers)
    mapping['crop_year'] = _resolve_crop_year(cols, member, headers)
    hazard_specs = {
        'hazard_drought': (('DROUGHT',), ('DROUGHT',), ()),
        'hazard_flood': (('FLOOD FLASH FLOODING', 'FLOOD FLASH FLOOD', 'FLOOD'), ('FLOOD',), ()),
        'hazard_freeze': (('FROST FREEZE', 'FROST FREEZING', 'FREEZE', 'FROST'), ('FREEZE',), ()),
        'hazard_fire': (('FIRE WILDFIRE', 'FIRE', 'WILDFIRE'), ('FIRE',), ()),
        'hazard_heat': (('HEAT EXCESSIVE HEAT', 'EXCESSIVE HEAT', 'HEAT'), ('HEAT',), ()),
    }
    for name, spec in hazard_specs.items():
        mapping[name] = _pick(cols, exact=spec[0], all_terms=spec[1], exclude=spec[2], member=member, headers=headers)
    missing = [name for name, value in mapping.items() if value is None]
    if missing:
        _fail('required source columns', 'missing canonical fields ' + str(missing) + ' with resolved mapping ' + str(mapping), 'FIPS, County, State, Designation Code, Designation Number, Approval date, Description, a crop or calendar disaster year column, and the five hazard flag columns', member=member, headers=headers, missing=missing)
    return mapping


def _header_score(cells):
    joined = ' '.join(_norm_key(c) for c in cells if _clean_text(c))
    score = 0
    for tok in ('FIPS', 'COUNTY', 'STATE', 'DESIGNATION', 'APPROVAL'):
        if tok in joined:
            score += 2
    for tok in ('DESCRIPTION', 'YEAR', 'DROUGHT', 'FLOOD', 'FREEZE', 'FIRE', 'HEAT'):
        if tok in joined:
            score += 1
    return score


def _best_header_index(head):
    best_idx = None
    best_score = -1
    for i in range(len(head)):
        score = _header_score(head.iloc[i].tolist())
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx, best_score


def _read_summary(path, year):
    path = Path(path)
    if path.suffix.lower() not in ('.xlsx', '.xls'):
        _fail('workbook format', path.name, 'an xlsx or xls annual designation workbook', member=path.name)
    try:
        xls = pd.ExcelFile(path)
    except Exception as exc:
        _fail('workbook readable', str(exc), 'a valid Excel workbook readable by the installed pandas engines', member=path.name)
    names = list(xls.sheet_names)
    preferred = []
    other = []
    for name in names:
        if 'SUMMARY' in _norm_key(name):
            preferred.append(name)
        else:
            other.append(name)
    order = (preferred + other)[:MAX_SHEET_HEAD_SCANS]
    best = None
    for name in order:
        try:
            head = pd.read_excel(path, sheet_name=name, header=None, dtype=str, nrows=15)
        except Exception:
            continue
        idx, score = _best_header_index(head)
        bonus = 3 if 'SUMMARY' in _norm_key(name) else 0
        total = score + bonus
        if best is None or total > best[0]:
            best = (total, name, idx, score, head)
        if best[3] >= 6 and 'SUMMARY' in _norm_key(best[1]):
            break
    if best is None or best[2] is None or best[3] < 4:
        _fail('workbook header row', 'sheet names ' + str(names) + ' with best header score ' + str(-1 if best is None else best[3]), 'a sheet whose header row names FIPS, County, State and designation fields', member=path.name, headers=names)
    _, sheet, idx, score, head = best
    row_values = head.iloc[int(idx)].tolist() if len(head) > 0 else []
    joined = ' '.join(_norm_key(v) for v in row_values if _clean_text(v))
    if 'FIPS' not in joined or 'COUNTY' not in joined:
        _fail('workbook header row', 'selected sheet ' + str(sheet) + ' and header row index ' + str(idx) + ' with values ' + str(row_values), 'a header row naming FIPS and County', member=path.name, headers=row_values)
    try:
        df = pd.read_excel(path, sheet_name=sheet, header=int(idx), dtype=str)
    except Exception as exc:
        _fail('workbook table readable', str(exc), 'table readable with detected header row index ' + str(idx), member=path.name, headers=row_values)
    df = df.dropna(how='all')
    cleaned = [_clean_text(c) for c in df.columns]
    duplicates = []
    for value in cleaned:
        if value and cleaned.count(value) > 1 and value not in duplicates:
            duplicates.append(value)
    if duplicates:
        _fail('workbook header uniqueness', 'duplicate header names ' + str(duplicates), 'a header row with unique field names', member=path.name, headers=cleaned, missing=duplicates)
    df.columns = cleaned
    return df, sheet


def _parse_date(v):
    if pd.isna(v):
        return pd.NaT
    if isinstance(v, pd.Timestamp):
        return v.normalize()
    text = _clean_text(v)
    if not text:
        return pd.NaT
    low = text.lower()
    if low in ('nan', 'none', 'nat'):
        return pd.NaT
    if text.isdigit() and len(text) in (5, 6):
        number = int(text)
        if 20000 <= number <= 80000:
            return (pd.Timestamp('1899-12-30') + pd.to_timedelta(number, unit='D')).normalize()
    for fmt in ('%Y-%m-%d', '%m/%d/%Y', '%m/%d/%y', '%Y/%m/%d', '%d-%b-%Y', '%d-%b-%y', '%m-%d-%Y', '%m-%d-%y'):
        try:
            return pd.to_datetime(text, format=fmt).normalize()
        except Exception:
            pass
    try:
        out = pd.to_datetime(text, errors='coerce')
        if pd.isna(out):
            return pd.NaT
        return out.normalize()
    except Exception:
        return pd.NaT


def _clean_fips(v):
    if pd.isna(v):
        return None
    text = _clean_text(v).replace(',', '')
    if not text:
        return None
    while text.endswith('.0'):
        text = text[:-2]
    if not text.isdigit():
        return None
    if len(text) < 5:
        text = text.zfill(5)
    return text


def _to_flag(v):
    if v is None:
        return float('nan')
    try:
        if pd.isna(v):
            return float('nan')
    except Exception:
        pass
    if isinstance(v, bool):
        return 1 if v else 0
    text = _clean_text(v).upper()
    if text == '':
        return float('nan')
    if text in ('1', '1.0', 'TRUE', 'T', 'Y', 'YES'):
        return 1
    if text in ('0', '0.0', 'FALSE', 'F', 'N', 'NO'):
        return 0
    try:
        num = float(text)
    except Exception:
        return float('nan')
    if num == 1.0 or num == 0.0:
        return int(num)
    return float('nan')


def _value_counts_bounded(series, limit=15):
    counts = {}
    try:
        vc = series.value_counts(dropna=False)
    except Exception:
        return counts
    for key, value in list(vc.items())[:limit]:
        counts[str(key)] = int(value)
    return counts


def _has_workbook_signature(path):
    path = Path(path)
    try:
        if path.stat().st_size < 1024:
            return False
        suffix = path.suffix.lower()
        if suffix == '.xlsx':
            return zipfile.is_zipfile(path)
        if suffix == '.xls':
            with open(path, 'rb') as handle:
                return handle.read(8) == bytes([0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1])
        return False
    except Exception:
        return False


def _load_workbook_year(path, year):
    path = Path(path)
    df, sheet = _read_summary(path, year)
    raw_headers = list(df.columns)
    mapping = _resolve_columns(df, path.name, raw_headers)
    out = pd.DataFrame(index=df.index)
    for canon, actual in mapping.items():
        if canon == 'crop_year':
            continue
        out[canon] = df[actual]
    out['crop_year_raw'] = pd.to_numeric(df[mapping['crop_year']], errors='coerce')
    out['fips'] = out['fips'].map(_clean_fips)
    out['county'] = out['county'].map(_clean_text)
    out['state'] = out['state'].map(_clean_text)
    out['designation_number'] = out['designation_number'].map(_clean_text)
    out['description'] = out['description'].map(_clean_text)
    out['designation_code'] = pd.to_numeric(out['designation_code'], errors='coerce')
    out['approval_date'] = out['approval_date'].map(_parse_date)
    for hazard in HAZARDS:
        out[hazard] = out[hazard].map(_to_flag)
    hazard_vocab = {h: _value_counts_bounded(df[mapping[h]]) for h in HAZARDS}
    total = len(out)
    year_counts = _value_counts_bounded(out['crop_year_raw'])
    retained = out[out['crop_year_raw'] == year].copy()
    excluded = total - len(retained)
    if len(retained) == 0:
        _fail('crop year row filter', 'no rows with value ' + str(year) + ' in resolved column ' + str(mapping['crop_year']) + ' with observed parsed value counts ' + str(year_counts), 'at least one row whose crop or calendar disaster year equals the workbook crop year', member=path.name, headers=raw_headers)
    checks = [
        ('designation code completeness', int(retained['designation_code'].isna().sum()), 'no missing Designation Code among retained crop-year rows'),
        ('approval date parsing', int(retained['approval_date'].isna().sum()), 'every retained Approval date value parses'),
        ('FIPS parsing', int(retained['fips'].isna().sum()), 'every retained FIPS value is a numeric string of at least five digits'),
        ('state completeness', int((retained['state'] == '').sum()), 'nonempty State on every retained row'),
        ('designation number completeness', int((retained['designation_number'] == '').sum()), 'nonempty Designation Number on every retained row'),
    ]
    for name, bad, expected in checks:
        if int(bad) > 0:
            _fail(name, str(int(bad)) + ' bad values', expected, member=path.name, headers=raw_headers)
    code_counts = {}
    for key, value in retained['designation_code'].value_counts(dropna=False).items():
        code_counts[str(key)] = int(value)
    approval_year = retained['approval_date'].dt.year
    off_year = int((approval_year != year).sum())
    meta = {
        'sheet': sheet,
        'crop_header': mapping['crop_year'],
        'year_value_counts': year_counts,
        'total_rows': int(total),
        'excluded_rows': int(excluded),
        'approval_year_mismatch': off_year,
        'hazard_vocab': hazard_vocab,
    }
    return retained, sheet, mapping, excluded, code_counts, raw_headers, meta


def _population_flags(rows):
    flags = {}
    for fips, grp in rows.groupby('fips', sort=False):
        decision = grp['approval_date'].min()
        earliest = grp[grp['approval_date'] == decision]
        has_primary = bool((earliest['designation_code'] == 1).any())
        has_contiguous = bool((earliest['designation_code'] == 2).any())
        flags[fips] = (not has_primary) and has_contiguous
    return flags


def _state_counts(rows):
    counts = {}
    censored = {}
    for state, sgrp in rows.groupby('state', sort=False):
        sgrp = sgrp.sort_values(['approval_date', 'designation_number'], kind='mergesort')
        designations = set()
        primaries = set()
        by_date = {}
        skipped = 0
        for day, dgrp in sgrp.groupby('approval_date', sort=True):
            for _, record in dgrp.iterrows():
                if bool(record['_label_event']):
                    skipped += 1
                    continue
                designations.add(str(record['designation_number']))
                if int(record['designation_code']) == 1:
                    primaries.add(str(record['fips']))
            by_date[day] = (len(designations), len(primaries))
        counts[state] = by_date
        censored[state] = skipped
    return counts, censored


def _verify_state_counts(rows, counts, max_states=6):
    states = sorted(counts)
    if not states:
        _fail('state cumulative count verification', 'no state rows in the cumulative table', 'at least one state with cumulative counts')
    step = max(1, len(states) // max_states)
    checked = 0
    for state in states[::step][:max_states]:
        days = sorted(counts[state])
        if not days:
            continue
        for day in sorted(set([days[0], days[len(days) // 2], days[-1]])):
            sub = rows[(rows['state'] == state) & (rows['approval_date'] <= day) & (~rows['_label_event'])]
            designations = int(sub['designation_number'].nunique())
            primaries = int(sub.loc[sub['designation_code'] == 1, 'fips'].nunique())
            stored = counts[state][day]
            if (designations, primaries) != (int(stored[0]), int(stored[1])):
                _fail('state cumulative counts match causal recomputation', 'state ' + str(state) + ' decision date ' + str(day) + ' stored ' + str(stored) + ' recomputed ' + str((designations, primaries)), 'cumulative counts read only rows approved on or before the decision date and exclude later primary approvals that define a population county label')
            checked += 1
    return checked


def _build_year(rows, year, member, headers=None):
    rows = rows.copy()
    flags = _population_flags(rows)
    rows['_eligible'] = rows['fips'].map(flags)
    rows['_eligible'] = rows['_eligible'].fillna(False).astype(bool)
    rows['_label_event'] = (rows['designation_code'] == 1) & rows['_eligible']
    counts, censored = _state_counts(rows)
    verified = _verify_state_counts(rows, counts)
    records = []
    for fips, grp in rows.groupby('fips', sort=True):
        if not bool(flags.get(fips, False)):
            continue
        grp = grp.sort_values(['approval_date', 'designation_number'], kind='mergesort')
        decision = grp['approval_date'].min()
        earliest = grp[grp['approval_date'] == decision]
        contiguous = earliest[earliest['designation_code'] == 2]
        if len(contiguous) == 0:
            _fail('first-touch row selection', 'no contiguous row on the earliest date for FIPS ' + str(fips), 'at least one Designation Code 2 row on the earliest approval date', member=member, headers=headers)
        first = contiguous.iloc[0]
        if not str(first['county']).strip():
            _fail('county completeness for included row', 'empty County for FIPS ' + str(fips), 'nonempty County on the first-touch contiguous row', member=member, headers=headers)
        if not str(first['description']).strip():
            _fail('description completeness for included row', 'empty Description of disaster for FIPS ' + str(fips), 'nonempty Description of disaster because fast_track is derived from it', member=member, headers=headers)
        for hazard in HAZARDS:
            value = first[hazard]
            if pd.isna(value) or value not in (0, 1):
                _fail('hazard flag binary value for included row', 'field ' + hazard + ' holds ' + str(value) + ' for FIPS ' + str(fips), 'a 0 or 1 hazard flag with no missing value', member=member, headers=headers)
        state = str(first['state'])
        if state not in counts or decision not in counts[state]:
            _fail('state feature lookup', 'missing cumulative counts for state ' + state + ' and decision date ' + str(decision), 'state and decision date present in the cumulative count table', member=member, headers=headers)
        designations_to_date, primaries_to_date = counts[state][decision]
        later_primary = (grp['designation_code'] == 1) & (grp['approval_date'] > decision)
        target = int(bool(later_primary.any()))
        records.append({
            ID_COL: str(year) + '_' + str(fips),
            TIME_COL: str(year) + '-01-01T00:00:00.000',
            TARGET: target,
            'state': state,
            'approval_month': int(decision.month),
            'approval_day_of_year': int(decision.dayofyear),
            'hazard_drought': int(first['hazard_drought']),
            'hazard_flood': int(first['hazard_flood']),
            'hazard_freeze': int(first['hazard_freeze']),
            'hazard_fire': int(first['hazard_fire']),
            'hazard_heat': int(first['hazard_heat']),
            'fast_track': int('FAST TRACK' in _norm_key(first['description'])),
            'state_designations_to_date': int(designations_to_date),
            'state_primary_counties_to_date': int(primaries_to_date),
            'approval_date': decision.strftime('%Y-%m-%dT%H:%M:%S.000'),
            'county': str(first['county']),
            'designation_number': str(first['designation_number']),
        })
    frame = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    info = {
        'censored_label_events': int(rows['_label_event'].sum()),
        'censored_by_state': censored,
        'verified_state_dates': verified,
        'eligible_counties': len(frame),
    }
    return frame, info


def _check_2015_example(rows, member, headers):
    example = rows[(rows['fips'] == '04001') & (rows['designation_number'] == 'S3783')]
    observed = 'no matching row'
    ok = False
    if len(example) > 0:
        row = example.iloc[0]
        ok = (
            str(row['county']).strip().lower() == 'apache'
            and str(row['state']).strip().lower() == 'arizona'
            and int(row['designation_code']) == 1
            and row['approval_date'].strftime('%Y-%m-%d') == '2015-02-04'
            and 'FAST TRACK' in _norm_key(row['description'])
        )
        observed = ('FIPS ' + str(row['fips']) + ', County ' + str(row['county']) + ', State ' + str(row['state']) + ', Designation Code ' + str(row['designation_code']) + ', Designation Number ' + str(row['designation_number']) + ', Approval date ' + row['approval_date'].strftime('%Y-%m-%d') + ', Description of disaster ' + str(row['description']))
    expected = 'FIPS 04001, County Apache, State Arizona, Designation Code 1, Designation Number S3783, Approval date 2015-02-04, Description of disaster containing FAST TRACK'
    if not ok:
        _fail('CY2015 source example row', observed, expected, member=member, headers=headers)
    return {'check': 'CY2015 source example row', 'observed': observed, 'expected': expected, 'passed': True}


def _collect_workbook_links(page_path):
    text = Path(page_path).read_text(encoding='utf-8', errors='ignore')
    found = set()
    try:
        soup = BeautifulSoup(text, 'lxml')
        for anchor in soup.find_all('a', href=True):
            href = str(anchor['href']).strip()
            if not href or href.lower().startswith('javascript:'):
                continue
            found.add(urljoin(PAGE_URL, href))
    except Exception:
        pass
    out = set()
    for url in found:
        cleaned = url.strip().strip(chr(39) + chr(34) + chr(41) + chr(44) + chr(46) + chr(59))
        cleaned = cleaned.replace('&amp;', '&')
        low = urlparse(cleaned).path.lower()
        if low.endswith('.xlsx') or low.endswith('.xls'):
            out.add(cleaned)
    return out


def _year_from_url(url):
    name = unquote(urlparse(url).path.rsplit('/', 1)[-1])
    match = re.search('cy(20[0-9][0-9])', name, re.I)
    if match is not None:
        value = int(match.group(1))
        if 2010 <= value <= 2030:
            return value
    match = re.search('(20[0-9][0-9])', name)
    if match is not None:
        value = int(match.group(1))
        if 2010 <= value <= 2030:
            return value
    return None


def _score_url(url):
    low = unquote(url).lower()
    name = low.rsplit('/', 1)[-1]
    xlsx = 1 if name.endswith('.xlsx') else 0
    meta = 1 if 'metadata' in name else 0
    sec = 1 if 'sec_ytd' in name else 0
    revision = 1 if 'revision' in name else 0
    stamps = re.findall('20[0-9]{6}', name)
    latest = max(stamps) if stamps else ''
    return (xlsx, meta, sec, revision, latest)


def _publisher_urls(year):
    stamp = str(year)
    return [
        'https://www.fsa.usda.gov/sites/default/files/documents/METADATA_CY' + stamp + '_SEC_YTD.xlsx',
        'https://www.fsa.usda.gov/Internet/FSA_File/METADATA_CY' + stamp + '_SEC_YTD.xlsx',
    ]


def _fetch_workbook(year, candidates, cache, context=''):
    errors = []
    for idx, url in enumerate(candidates):
        parsed = urlparse(url)
        base = unquote(parsed.path.rsplit('/', 1)[-1])
        if not base:
            base = 'METADATA_CY' + str(year) + '_SEC_YTD.xlsx'
        base = re.sub('[^A-Za-z0-9._-]', '_', base)[:100]
        if not (base.lower().endswith('.xlsx') or base.lower().endswith('.xls')):
            base = base + '.xlsx'
        name = str(year) + '_candidate_' + str(idx) + '_' + base
        try:
            path = Path(fetch(url, cache, name))
        except Exception as exc:
            errors.append(url + ' produced ' + repr(exc))
            continue
        if _has_workbook_signature(path):
            return path, url
        errors.append(url + ' returned bytes without an xlsx or xls workbook signature')
    prefix = context + '; ' if context else ''
    _fail('publisher workbook download', prefix + '; '.join(errors)[:3000], 'a readable xlsx or xls annual designation workbook for crop year ' + str(year))


def build(output, cache):
    output = Path(output)
    cache = Path(cache)
    checks = []
    page_error = ''
    links = set()
    try:
        page_path = Path(fetch(PAGE_URL, cache, PAGE_NAME))
        links = _collect_workbook_links(page_path)
    except Exception as exc:
        page_error = repr(exc)
    by_year = {}
    for url in sorted(links):
        year = _year_from_url(url)
        if year in REQUIRED_YEARS:
            by_year.setdefault(year, []).append(url)
    selected = {}
    for year in sorted(by_year):
        selected[year] = sorted(by_year[year], key=lambda u: (_score_url(u), u))[-1]
    if links:
        checks.append({
            'check': 'publisher index page lists annual workbook files',
            'observed': 'workbook links ' + str(len(links)) + ' and crop years resolved ' + str(sorted(by_year.keys())),
            'expected': 'the FSA disaster designation page exposes xlsx or xls annual METADATA workbook links',
            'passed': True,
        })
    paths = {}
    used = {}
    for year in REQUIRED_YEARS:
        candidates = []
        if year in selected:
            candidates.append(selected[year])
        for url in _publisher_urls(year):
            candidates.append(url)
        deduped = []
        seen = set()
        for url in candidates:
            if url not in seen:
                seen.add(url)
                deduped.append(url)
        context = 'index page inspection reported ' + page_error if page_error else ''
        path, url = _fetch_workbook(year, deduped[:MAX_CANDIDATES_PER_YEAR], cache, context)
        paths[year] = path
        used[year] = url
        checks.append({
            'check': 'publisher workbook resolved for crop year ' + str(year),
            'observed': 'url ' + url + ' with sha256 ' + _sha256_file(path) + ', local name ' + path.name + ' and size ' + str(path.stat().st_size),
            'expected': 'a real FSA annual designation workbook for this crop year fetched through the supplied fetch helper',
            'passed': True,
        })
    frames = []
    for year in REQUIRED_YEARS:
        rows, sheet, mapping, excluded, code_counts, raw_headers, meta = _load_workbook_year(paths[year], year)
        checks.append({
            'check': 'crop-year column resolved for workbook ' + str(year),
            'observed': 'resolved year column ' + str(meta['crop_header']) + ' with total rows ' + str(meta['total_rows']) + ', rows excluded by the year filter ' + str(meta['excluded_rows']) + ', observed year value counts ' + str(meta['year_value_counts']) + ' and retained rows whose Approval date calendar year differs from the workbook year ' + str(meta['approval_year_mismatch']),
            'expected': 'a year column named CROP DISASTER YEAR in older workbooks or CALENDAR DISASTER YEAR in newer workbooks, resolved by header name; the frozen rule keeps rows whose value equals the workbook crop year',
            'passed': True,
        })
        checks.append({
            'check': 'workbook structure for crop year ' + str(year),
            'observed': 'sheet ' + str(sheet) + ', retained rows ' + str(len(rows)) + ', rows excluded by the year filter ' + str(excluded) + ', designation code counts ' + str(code_counts) + ', column mapping ' + str(mapping) + ' and raw hazard token vocabulary ' + str(meta['hazard_vocab']),
            'expected': 'SUMMARY-style sheet with the required designation fields present; retained rows match the workbook crop year; every designation code recorded so codes outside the population rule are counted rather than dropped',
            'passed': True,
        })
        if year == 2015:
            checks.append(_check_2015_example(rows, paths[year].name, raw_headers))
        df, info = _build_year(rows, year, paths[year].name, raw_headers)
        if len(df) == 0:
            _fail('eligible population for crop year ' + str(year), '0 records', 'at least one first-touch contiguous county record', member=paths[year].name, headers=raw_headers)
        checks.append({
            'check': 'first-touch contiguous population for crop year ' + str(year),
            'observed': 'eligible rows ' + str(len(df)) + ', positives ' + str(int(df[TARGET].sum())) + ' and later primary approvals censored from state cumulative features ' + str(info['censored_label_events']),
            'expected': 'nonempty population with a binary upgrade target and no scored label event inside the cumulative features',
            'passed': True,
        })
        checks.append({
            'check': 'causal state cumulative counts for crop year ' + str(year),
            'observed': 'state decision dates recomputed ' + str(info['verified_state_dates']) + ' with later primary approvals censored ' + str(info['censored_label_events']),
            'expected': 'recomputation from rows approved on or before each decision date matches the stored counts, and no population county later primary approval enters a cumulative count',
            'passed': True,
        })
        if year in TRAIN_YEARS:
            split = 'train'
        elif year in EVAL_YEARS:
            split = 'eval'
        elif year in HOLDOUT_YEARS:
            split = 'holdout'
        else:
            continue
        df['_split'] = split
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    duplicate_count = int(all_df[ID_COL].duplicated().sum())
    if duplicate_count:
        _fail('stable ID uniqueness', str(duplicate_count) + ' duplicate identifiers among constructed rows', 'zero duplicate record_id values', member='constructed rows')
    checks.append({'check': 'stable ID uniqueness', 'observed': 'duplicate record_id count ' + str(duplicate_count), 'expected': 'zero duplicate record_id values', 'passed': True})
    target_values = sorted(int(v) for v in all_df[TARGET].unique().tolist())
    if not set(target_values).issubset({0, 1}):
        _fail('binary target values', str(target_values), 'target values only 0 and 1', member='constructed rows')
    checks.append({'check': 'binary target values', 'observed': 'target values ' + str(target_values), 'expected': 'target values only 0 and 1', 'passed': True})
    for flag in HAZARDS + ['fast_track']:
        values = sorted(int(v) for v in all_df[flag].unique().tolist())
        if not set(values).issubset({0, 1}):
            _fail('binary feature values', flag + ' holds ' + str(values), '0 or 1', member='constructed rows')
    checks.append({'check': 'binary hazard and fast_track features', 'observed': 'all values are 0 or 1', 'expected': 'binary flag features with no coerced missing value', 'passed': True})
    if (all_df['state_designations_to_date'] < 1).any():
        _fail('state designation count lower bound', 'minimum ' + str(int(all_df['state_designations_to_date'].min())), 'at least one distinct designation number approved on or before the decision date', member='constructed rows')
    checks.append({'check': 'state designation count lower bound', 'observed': 'minimum ' + str(int(all_df['state_designations_to_date'].min())), 'expected': 'at least 1', 'passed': True})
    if (all_df['state_primary_counties_to_date'] < 0).any():
        _fail('state primary county count lower bound', 'minimum ' + str(int(all_df['state_primary_counties_to_date'].min())), 'nonnegative count', member='constructed rows')
    checks.append({'check': 'state primary county count lower bound', 'observed': 'minimum ' + str(int(all_df['state_primary_counties_to_date'].min())), 'expected': 'nonnegative integer count of counties primary from their first designation', 'passed': True})
    if (all_df['approval_month'] < 1).any() or (all_df['approval_month'] > 12).any():
        _fail('approval month range', 'min ' + str(int(all_df['approval_month'].min())) + ' and max ' + str(int(all_df['approval_month'].max())), '1 through 12', member='constructed rows')
    checks.append({'check': 'approval month range', 'observed': str(int(all_df['approval_month'].min())) + ' through ' + str(int(all_df['approval_month'].max())), 'expected': '1 through 12', 'passed': True})
    if (all_df['approval_day_of_year'] < 1).any() or (all_df['approval_day_of_year'] > 366).any():
        _fail('approval day of year range', 'min ' + str(int(all_df['approval_day_of_year'].min())) + ' and max ' + str(int(all_df['approval_day_of_year'].max())), '1 through 366', member='constructed rows')
    checks.append({'check': 'approval day of year range', 'observed': str(int(all_df['approval_day_of_year'].min())) + ' through ' + str(int(all_df['approval_day_of_year'].max())), 'expected': '1 through 366', 'passed': True})
    for split, rel in [('train', 'public/train.csv'), ('eval', 'public/eval.csv'), ('holdout', 'private/holdout.csv')]:
        part = all_df[all_df['_split'] == split].copy()
        if len(part) == 0:
            _fail('split population', 'empty ' + split, 'nonempty split', member=rel)
        part = part[OUTPUT_COLUMNS]
        part = part.sort_values([TIME_COL, ID_COL], kind='mergesort').reset_index(drop=True)
        if list(part.columns) != OUTPUT_COLUMNS:
            _fail('output column order', str(list(part.columns)), str(OUTPUT_COLUMNS), member=rel)
        if not part[TIME_COL].is_monotonic_increasing:
            _fail('deterministic sort', 'time column not monotonic in ' + rel, 'rows sorted by crop_year_start then record_id', member=rel)
        if (part[EVENT_KEY].astype(str).str.len() < 10).any():
            _fail('event key completeness', 'empty or short approval_date in ' + rel, 'ISO approval date on every row', member=rel)
        missing_features = [c for c in FEATURES if part[c].isna().any()]
        if missing_features:
            _fail('declared feature completeness', 'missing features ' + str(missing_features), 'no missing declared feature values', member=rel, headers=list(part.columns), missing=missing_features)
        positives = int(part[TARGET].sum())
        if positives == 0:
            _fail('positive label presence in split ' + split, '0 positives', 'at least one positive upgrade in each split', member=rel)
        path = output / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_csv(path, index=False)
        checks.append({'check': 'written split ' + split, 'observed': 'rows ' + str(len(part)) + ', positives ' + str(positives) + ' and columns ' + str(list(part.columns)), 'expected': 'declared columns, sorted rows, nonempty positive class', 'passed': True})
    return checks
