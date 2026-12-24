"""Local-only CSV intake and deterministic, physically separate partitions."""
from array import array
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import csv
from datetime import date, datetime
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tempfile
import unicodedata

PARTS = ('train', 'validation', 'test')
_MISSING = frozenset(('', 'null', 'nan', 'na', 'n/a', 'none', '\\n'))
MAX_CSV_BYTES = 200 * 1024**2
_INTERNAL = ('__event', '__month', '__group')
_RESERVED = {*_INTERNAL, '__proto__', 'constructor', 'prototype'}
_ROLES = {
    'target': ('y_label', 'target', 'label', 'y', 'bad', 'default', 'is_bad',
               'event', '坏样本', '好坏标签', '标签', '目标'),
    'group': ('fin_cust_id', 'customer_id', 'cust_id', 'borrower_id', 'user_id',
              'client_id', 'customer', '客户号', '客户编号', '客户id'),
    'date': ('credit_create_date', 'month', 'date', 'apply_date', 'loan_date',
             'observation_date', 'application_date', 'as_of', '月份', '日期', '申请日期'),
    'flag': ('split_flag', 'split', 'dataset_split', 'sample_type', 'oot_type', '划分标记'),
}
_RISKY = re.compile(
    r'(^|_)(id|uuid|guid|mobile|phone|address|name|email|passport|ssn|'
    r'target|label|y|bad|default|outcome|postloan|fraud_label|'
    r'timestamp|split|flag_split|rowid|index)(_|$)|(^|_)(date|month|repayment|oot_type)$|'
    r'(证件号|身份证|手机号|电话|姓名|客户号|客户编号|住址|贷后|目标变量|好坏标签|'
    r'^(?:case|user|loan|customer|client|borrower|cust|record)id$)', re.I)


def _notify(progress, fraction, text):
    if progress:
        progress(fraction, text)


def _file_hash(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('数据文件不可用')
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _format(path):
    if (path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_CSV_BYTES):
        raise ValueError('请提供非空的本地 CSV，文件上限为 200 MiB；超过 500 MiB 请联系作者评估大文件方案')
    with path.open('rb') as stream:
        head = stream.read(65536)
    if b'\x00' in head or head.startswith((b'PK\x03\x04', b'%PDF', b'\x80', b'\x1f\x8b')):
        raise ValueError('只接受无压缩的文本 CSV 文件')
    sample = head.rsplit(b'\n', 1)[0] if b'\n' in head else head
    encoding = 'utf-8-sig'
    try:
        sample.decode(encoding)
    except UnicodeDecodeError:
        encoding = 'gb18030'
    try:
        first = sample.decode(encoding).splitlines()[0]
        sizes = [(len(next(csv.reader([first], delimiter=d))), d) for d in (',', '\t', ';', '|')]
    except (IndexError, UnicodeError, csv.Error, StopIteration):
        raise ValueError('无法识别 CSV 表头或文本编码') from None
    return encoding, max(sizes, key=lambda item:item[0])[1]


@contextmanager
def _source(path, encoding, delimiter):
    try:
        with path.open('r', encoding=encoding, newline='') as src:
            reader = csv.reader(src, delimiter=delimiter, strict=True)
            header = [unicodedata.normalize('NFKC', c.strip()) for c in next(reader, [])]
            unique = {c.casefold() for c in header}
            if not 2 <= len(header) <= 512 or len(unique) != len(header):
                raise ValueError('需要 2 到 512 个互不重复的列名')
            if any(not c or len(c) > 160 or c.casefold() in _RESERVED
                   or c[0] in '=+-@' or re.search(r'[<>\x00-\x1f\x7f]', c)
                   for c in header):
                raise ValueError('列名为空、过长或包含不安全字符')
            yield header, reader
    except (UnicodeError, csv.Error):
        raise ValueError('CSV 编码、引号或单元格长度无效') from None


def _checked(rows, width):
    max_rows = min(2_000_000, 100_000_000 // width)
    n = 0
    for n, row in enumerate(rows, 1):
        if n > max_rows:
            raise ValueError('CSV 超过 200 万行或 1 亿单元格上限')
        if len(row) != width:
            raise ValueError('存在字段数与表头不一致的记录')
        if any(len(v) > 16384 or '\x00' in v for v in row):
            raise ValueError('单元格过长或存在二进制内容')
        yield row
    if not n:
        raise ValueError('CSV 没有样本记录')


def inspect_csv(path, strict=True):
    """Validate structure without exposing sample rows or label values."""
    if type(strict) is not bool:
        raise ValueError('盲测模式必须为布尔值')
    path = Path(path)
    encoding, delimiter = _format(path)
    with _source(path, encoding, delimiter) as (header, reader):
        n = sum(1 for _ in _checked(reader, len(header)))
        indexed = {col.casefold(): col for col in header}
        suggested = {role: next((indexed[c] for c in choices if c in indexed), '')
                     for role, choices in _ROLES.items()}
    result = dict(columns=header, suggested=suggested, encoding=encoding, delimiter=delimiter)
    if not strict:
        result['n'] = n
    return result


def content_identity(path):
    """Fingerprint a normalized table multiset, preserving duplicate counts.

    A source-file hash remains useful for integrity. This additional identity
    is independent of column order, row order, BOM, record separators, quoting
    and delimiter. The parser rejects NUL, so NUL safely delimits fields.
    """
    path = Path(path)
    with _source(path, *_format(path)) as (header, reader):
        names = [c.casefold() for c in header]
        order = sorted(range(len(names)), key=names.__getitem__)
        digest = hashlib.sha256(b'risk-os-table-v1\0')
        digest.update(hashlib.sha256('\0'.join(names[j] for j in order).encode()).digest())
        hashes = []
        for row in _checked(reader, len(names)):
            canonical = '\0'.join(row[j].strip() for j in order)
            hashes.append(hashlib.sha256(canonical.encode()).digest())
        hashes.sort()
        for chunk in hashes:
            digest.update(chunk)
        return digest.hexdigest()


@lru_cache(maxsize=2048)
def _month(raw):
    value = str(raw).strip()
    try:
        if re.fullmatch(r'[0-9]{6}', value):
            d = date(int(value[:4]), int(value[4:]), 1)
        elif match := re.fullmatch(r'([0-9]{4})[-/.]([0-9]{1,2})(?:[-/.]([0-9]{1,2}))?', value):
            d = date(int(match[1]), int(match[2]), int(match[3] or 1))
        elif re.fullmatch(r'[0-9]{8}', value):
            d = date.fromisoformat(value)
        elif re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}[T ].+', value):
            d = datetime.fromisoformat(value).date()
        else:
            raise ValueError
        return f'{d.year:04d}{d.month:02d}'
    except (ValueError, OverflowError):
        raise ValueError('日期缺失或错误，请使用 YYYYMM、YYYYMMDD 或常规日期格式') from None


def _ordinal(month):
    return int(month[:4])*12 + int(month[4:])


def _label(value):
    value = str(value).strip()
    if re.fullmatch(r'[01]\.0+', value):
        return value[0]
    return value


def _setup(header, config):
    names = {k:config.get(k) or '' for k in ('target','group','date','flag')}
    chosen = [v for v in names.values() if v]
    if not names['target'] or any(not isinstance(c, str) or c not in header for c in chosen):
        raise ValueError('请指定目标列，并检查所选字段是否存在')
    if len(set(chosen)) != len(chosen):
        raise ValueError('目标、客户、日期和划分标记不可复用同一列')
    if type(config.get('strict', True)) is not bool:
        raise ValueError('盲测模式必须为布尔值')
    mode = config.get('mode', 'ratio')
    if mode not in ('ratio', 'time', 'flag'):
        raise ValueError('划分方式无效')
    seed = config.get('seed', 42)
    if type(seed) is not int or not 0 <= seed <= 2**32-1:
        raise ValueError('随机种子需为 0 到 4294967295 的整数')
    neg, pos = _label(config.get('negative', '0')), _label(config.get('positive', '1'))
    if neg == pos or any(c.lower() in _MISSING for c in (neg,pos)):
        raise ValueError('正负标签必须不同且非空')
    ix = {k:header.index(v) if v else None for k,v in names.items()}
    features = [i for i,c in enumerate(header) if c not in chosen and not _RISKY.search(c)]
    if not features:
        raise ValueError('没有可用的非标识特征，请检查表头和字段角色')
    return mode, seed, {neg:0, pos:1}, ix, features


def _ratios(config):
    ratios = config.get('ratios', [70,15,15])
    if (not isinstance(ratios, (tuple,list)) or len(ratios) != 3 or
            any(type(r) not in (int,float) or not 0 < r < 100 for r in ratios)
            or abs(sum(ratios)-100) > 1e-8):
        raise ValueError('划分比例应为三个正数且合计 100%')
    return ratios


def _stratify(rows_by_label, assignment, ratios, seed):
    """Allocate exact per-label row counts with a floor of one per partition."""
    rng = random.Random(seed)
    for indices in rows_by_label:
        if len(indices) < 3:
            raise ValueError('分层三分要求每类至少 3 条有效记录')
        rng.shuffle(indices)
        expected = [len(indices)*r/100 for r in ratios]
        sizes = [max(1, int(n)) for n in expected]
        while sum(sizes) > len(indices):
            j = max((j for j in range(3) if sizes[j]>1), key=lambda j:sizes[j]-expected[j])
            sizes[j] -= 1
        while sum(sizes) < len(indices):
            sizes[max(range(3), key=lambda j:expected[j]-sizes[j])] += 1
        for idx,i in enumerate(indices):
            assignment[i] = int(idx>=sizes[0]) + int(idx>=sizes[0]+sizes[1])


def _plan(rows, header, config, progress):
    mode, seed, label_map, ix, features = _setup(header,config)
    ratios = _ratios(config) if mode == 'ratio' else None
    tags = {}
    if mode == 'flag':
        mapping = config.get('flag_map')
        if ix['flag'] is None or not isinstance(mapping,dict) or not mapping:
            raise ValueError('按标记划分需指定标记列和完整映射')
        for key, part in mapping.items():
            value = str(key).strip()
            if not value or value in tags or part not in PARTS:
                raise ValueError('划分标记重复、为空或映射错误')
            tags[value] = PARTS.index(part)
        if set(tags.values()) != {0,1,2}:
            raise ValueError('划分标记需要完整映射到三段')
    if mode == 'time':
        if ix['date'] is None:
            raise ValueError('按时间划分需要日期列')
        end0, end1 = _month(str(config.get('train_end'))), _month(str(config.get('validation_end')))
        if end0 >= end1:
            raise ValueError('训练末月必须早于验证末月')
    window = config.get('window') or 0
    cutoff = config.get('cutoff')
    if (type(window) is not int or not 0 <= window <= 600 or
            (window and not cutoff) or (cutoff and ix['date'] is None)):
        raise ValueError('成熟度需指定日期列、数据截止月及有效的表现月数')
    max_month = _ordinal(_month(str(cutoff))) if cutoff else None
    by_label = [array('I'), array('I')]
    customer_ids, ids = {}, array('I')
    first_part = bytearray()
    assignment = bytearray()
    outcomes = bytearray()
    has_group = ix['group'] is not None
    excluded = dict(gray=0, group_overlap=0, immature=0)
    prefix = ('risk-os-demo-v1|' if seed == 42 else f'risk-os-v1|{seed}|').encode()
    for i,row in enumerate(_checked(rows, len(header))):
        if i % 16384 == 0:
            _notify(progress, 0.04 + 0.25*i/(i+200000), '检查标签、客户及分区')
        y = label_map.get(_label(row[ix['target']]))
        assignment.append(3)
        outcomes.append(y if y is not None else 255)
        if has_group:
            ids.append(0)
        if y is None:
            excluded['gray'] += 1
            continue
        month = _month(row[ix['date']]) if ix['date'] is not None else ''
        if mode == 'time':
            p = int(month > end0) + int(month > end1)
        elif mode == 'flag':
            p = tags.get(row[ix['flag']].strip())
            if p is None:
                raise ValueError('存在缺失或未映射的划分标记')
        else:
            p = 0
        if max_month is not None:
            limit = max_month
            if mode == 'time' and p<2:
                limit = min(limit, _ordinal((end0,end1)[p]))
            if _ordinal(month)+window > limit:
                excluded['immature'] += 1
                continue
        if has_group:
            key = row[ix['group']].strip()
            if key.lower() in _MISSING:
                raise ValueError('客户键存在空值，无法保证客户互斥')
            if mode == 'ratio':
                bucket = int.from_bytes(hashlib.sha256(prefix+key.encode()).digest()[:8], 'big')%10000
                p = int(bucket>=ratios[0]*100) + int(bucket>=(ratios[0]+ratios[1])*100)
            cid = customer_ids.setdefault(key,len(customer_ids))
            ids[i] = cid
            if cid == len(first_part):
                first_part.append(p)
            elif mode == 'flag' and first_part[cid] != p:
                raise ValueError('同一客户映射到多个分区，请调整标记')
            else:
                first_part[cid] = min(first_part[cid],p)
        elif mode == 'ratio':
            by_label[y].append(i)
        assignment[i] = p
    if has_group and mode == 'time':
        for i,p in enumerate(assignment):
            if p<3 and first_part[ids[i]] != p:
                excluded['group_overlap'] += 1
                assignment[i] = 3
    if not has_group and mode == 'ratio':
        _stratify(by_label,assignment,ratios,seed)
    counts = [[0,0] for _ in PARTS]
    for p,y in zip(assignment,outcomes):
        if p<3:
            counts[p][y] += 1
    if any(sum(c)==0 for c in counts) or any(min(c)==0 for c in counts[:2]):
        raise ValueError('划分后存在空分区，或训练、验证段缺少某类样本，请检查样本与配置')
    if sum(map(sum,counts))+sum(excluded.values())!=len(assignment):
        raise ValueError('样本分区对账失败')
    return assignment, outcomes, ids, features, excluded, ix


def _sensitive(counts):
    n,events = counts
    return n < 30 or min(events, n-events) < 10


def _materialize(path, fmt, header, plan, temp, strict, progress):
    assignment, outcomes, ids, feature_ix, excluded, ix = plan
    fields = [header[i] for i in feature_ix]
    groups_per_part = [{} for _ in PARTS]
    counts = {part:dict(n=0, events=0) for part in PARTS}
    monthly = defaultdict(lambda: [0,0])
    numeric = [True]*len(fields)
    with ExitStack() as stack:
        writers = []
        for part in PARTS:
            dest = temp / part
            dest.mkdir(mode=0o700)
            stream = stack.enter_context((dest/'data.csv').open('x',encoding='utf-8',newline=''))
            writer = csv.writer(stream, lineterminator='\r\n')
            writer.writerow([*_INTERNAL,*fields])
            writers.append(writer)
        with _source(path,*fmt) as (cols, raw):
            if cols != header:
                raise ValueError('输入文件已变更')
            for i,row in enumerate(raw):
                if i % 8192 == 0:
                    _notify(progress, 0.32+0.60*i/len(assignment), '写入独立分区')
                if i>=len(assignment) or len(row)!=len(header):
                    raise ValueError('输入文件已变更')
                p = assignment[i]
                if p == 3:
                    continue
                group = ''
                if ids:
                    members = groups_per_part[p]
                    group = members.setdefault(ids[i],len(members))
                month = _month(row[ix['date']]) if ix['date'] is not None else ''
                y = outcomes[i]
                if month and (p < 2 or not strict):
                    monthly[month][0] += 1
                    monthly[month][1] += y
                counts[PARTS[p]]['n'] += 1
                counts[PARTS[p]]['events'] += y
                values = [row[j].strip() for j in feature_ix]
                if p == 0:
                    for j,v in enumerate(values):
                        if not numeric[j] or v.lower() in _MISSING:
                            continue
                        try:
                            x = float(v)
                        except ValueError:
                            numeric[j] = False
                        else:
                            if not math.isfinite(x) or abs(x) > 1e100:
                                raise ValueError('特征存在非有限数值或绝对值超过 1e100')
                writers[p].writerow([y,month,group,*values])
    kinds = {k:'numeric' if numeric[i] else 'category' for i,k in enumerate(fields)}
    train_digest = _file_hash(temp/'train'/'data.csv')
    for i,part in enumerate(PARTS):
        dest = temp/part
        content = dest/'data.csv'
        content.chmod(0o600)
        meta = dict(version=1, part=part, digest=_file_hash(content), train_digest=train_digest,
                    kinds=kinds, dated=ix['date'] is not None, grouped=bool(ids),
                    n=counts[part]['n'])
        (dest/'meta.json').write_text(json.dumps(meta,ensure_ascii=False),encoding='utf-8')
        (dest/'meta.json').chmod(0o600)
        if ids:
            counts[part]['customers'] = len(groups_per_part[i])
        counts[part]['rate'] = counts[part]['events']/counts[part]['n']
    if strict:
        del counts['test']
    n = sum(v['n'] for v in counts.values())
    events = sum(v['events'] for v in counts.values())
    customers = sum(v['customers'] for v in counts.values()) if ids else None
    # Suppress the complement too if one slice would be recoverable from the total.
    hidden = {m for m,c in monthly.items() if _sensitive(c)}
    if len(hidden)==1 and len(monthly)>1:
        hidden.add(min(set(monthly)-hidden,key=lambda m:(monthly[m][0],m)))
    month_counts = [dict(month=m,n=None,events=None,rate=None,suppressed=True)
                    if m in hidden else dict(month=m,n=a,events=b,rate=b/a,suppressed=False)
                    for m,(a,b) in sorted(monthly.items())]
    profile = dict(scope='development' if strict else 'all', n=n, events=events,
                   rate=events/n, customers=customers, month_counts=month_counts,
                   types=dict(numeric=sum(numeric),category=len(fields)-sum(numeric)),
                   excluded=None if strict else excluded)
    return counts,profile,fields


def freeze(path, folder, config, progress=None):
    """Create an immutable directory of disjoint partitions or publish nothing."""
    path, folder = Path(path), Path(folder)
    if not isinstance(config,dict):
        raise ValueError('请提供有效的划分配置')
    if folder.is_symlink() or (folder.exists() and (not folder.is_dir() or any(folder.iterdir()))):
        raise ValueError('分区目录不可覆盖，请创建新版本')
    strict = config.get('strict',True)
    fmt = _format(path)
    digest = _file_hash(path)
    _notify(progress,0,'准备冻结样本')
    with _source(path,*fmt) as (header, rows):
        plan = _plan(rows,header,config,progress)
    _notify(progress,0.31,'校验分区守恒')
    folder.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix='.freeze-') as work:
        temp = Path(work)/'snapshot'
        temp.mkdir(mode=0o700)
        counts,profile,fields = _materialize(path,fmt,header,plan,temp,strict,progress)
        if _file_hash(path)!=digest:
            raise ValueError('数据在分区过程中发生变化，未发布')
        _notify(progress,1,'分区已校验')
        if folder.is_symlink() or (folder.exists() and any(folder.iterdir())):
            raise ValueError('分区目录已被使用')
        temp.replace(folder)
    warnings = []
    if not config.get('group'):
        warnings.append('未指定客户键，无法验证跨段客户交集。')
    if config.get('mode') == 'time':
        if config.get('group'):
            warnings.append('客户仅保留最早所属段，复贷客群代表性需另行验证。')
        if not config.get('cutoff'):
            warnings.append('未校验表现窗和成熟截止日，本次仅为时间切分。')
    if len(fields)<len(header)-sum(v is not None for v in plan[-1].values()):
        warnings.append('疑似标识、标签或时间列已从候选特征中排除。')
    if not strict:
        warnings.append('探索模式可见测试汇总，不作为严格盲测依据。')
    if any(m['suppressed'] for m in profile['month_counts']):
        warnings.append('部分月份样本稀疏，已隐藏该月及必要的互补统计。')
    if profile['rate'] < .01:
        warnings.append('事件率低于 1%，建议同时关注 AP、Lift、捕获率与校准。')
    return dict(counts=counts,profile=profile,features=fields,warnings=warnings)


@contextmanager
def _partition(folder, part):
    if part not in PARTS:
        raise ValueError('未知分区')
    directory = Path(folder)/part
    data, metadata = directory/'data.csv', directory/'meta.json'
    if directory.is_symlink() or metadata.is_symlink() or not metadata.is_file():
        raise ValueError('分区元数据不可用')
    try:
        meta = json.loads(metadata.read_text(encoding='utf-8'))
        if (meta['version']!=1 or meta['part']!=part or meta['digest']!=_file_hash(data)
                or part=='train' and meta['train_digest']!=meta['digest']):
            raise ValueError('分区校验失败，请重新冻结')
        with data.open(encoding='utf-8', newline='') as stream:
            rows = csv.reader(stream,strict=True)
            if next(rows,[]) != [*_INTERNAL,*meta['kinds']]:
                raise ValueError('分区字段不匹配')
            yield meta,rows
    except (json.JSONDecodeError,UnicodeError,csv.Error):
        raise ValueError('分区格式损坏') from None


def groups(folder,part):
    """Per-partition opaque cluster numbers for local evaluation only."""
    with _partition(folder,part) as (meta,rows):
        return array('I',(int(row[2]) for row in rows)) if meta['grouped'] else None
