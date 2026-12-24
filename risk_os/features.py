"""Fit descriptive and WOE transforms exclusively on a frozen training partition."""
from array import array
from bisect import bisect_left
from collections import Counter
import hashlib
import math
import random

from .dataset import _MISSING, _notify, _partition, _sensitive


def _number(x):
    if type(x) not in (float,int) or not -1e100 <= x <= 1e100:
        raise ValueError('请填写有限数值')
    return float(x)


def _numbers(values):
    if not isinstance(values,list) or len(values)>50:
        raise ValueError('切点或特殊值必须为最多 50 项的数值列表')
    return [_number(x) for x in values]


def _numeric(v):
    if v.lower() in _MISSING:
        return math.nan
    try:
        x = float(v)
    except (ValueError,OverflowError):
        raise ValueError('数值特征遇到不能解析的记录，请核对字段类型') from None
    if not math.isfinite(x) or abs(x)>1e100:
        raise ValueError('数值特征超出允许范围')
    return x


def _token(v):
    return hashlib.sha256(('risk-os-category-v1:'+v).encode()).hexdigest()


def _read_training(folder,progress):
    """Use bounded dictionaries. Infer no rules on validation or test."""
    with _partition(folder,'train') as (meta,rows):
        names = list(meta['kinds'])
        columns = [array('d') if kind=='numeric' else array('I') for kind in meta['kinds'].values()]
        maps = [None if values.typecode=='d' else {} for values in columns]
        flags = [False]*len(maps)
        y = bytearray()
        for i,row in enumerate(rows):
            if i%8192==0:
                _notify(progress,0.22*i/meta['n'],'读取训练特征')
            y.append(int(row[0]))
            for j,v in enumerate(row[3:]):
                mapping = maps[j]
                if mapping is None:
                    columns[j].append(_numeric(v))
                elif v.lower() in _MISSING:
                    columns[j].append(0)
                elif len(mapping)>=4096 and v not in mapping:
                    flags[j] = True
                    columns[j].append(4097)
                else:
                    columns[j].append(mapping.setdefault(v,len(mapping)+1))
        if len(y)!=meta['n'] or set(y)!={0,1}:
            raise ValueError('训练数据不完整或缺少标签类别')
        return meta['train_digest'],names,columns,maps,flags,y


def _quantile(values,q):
    if not values:
        return None
    pos=(len(values)-1)*q
    a=int(pos)
    frac=pos-a
    return values[a]*(1-frac)+values[a+1]*frac if frac else values[a]


def _equal_frequency(values,k):
    if not values:
        return []
    return sorted({values[(len(values)*j-1)//k] for j in range(1,k)}-{values[-1]})


def _tree(values, labels, ordered, k):
    """Greedy Gini splits on a training-only nearest-rank candidate grid."""
    grid=_equal_frequency(ordered, min(128,len(ordered)))
    if not grid:
        return []
    counts=[[0,0] for _ in range(len(grid)+1)]
    for x,y in zip(values,labels,strict=True):
        if not math.isnan(x):
            counts[bisect_left(grid,x)][y]+=1
    minimum=max(2,math.ceil(.02*len(ordered)))
    splits=[0,len(counts)]
    for _ in range(k-1):
        gain,chosen=0,None
        for start,end in zip(splits,splits[1:]):
            bad=sum(c[1] for c in counts[start:end])
            n=sum(sum(c) for c in counts[start:end])
            left=left_bad=0
            for boundary in range(start+1,end):
                good_i,bad_i=counts[boundary-1]
                left+=good_i+bad_i
                left_bad+=bad_i
                right=n-left
                if min(left,right)<minimum:
                    continue
                score=left*right/n*(left_bad/left-(bad-left_bad)/right)**2
                if score>gain:
                    gain,chosen=score,boundary
        if not chosen:
            break
        splits.append(chosen)
        splits.sort()
    return [grid[s-1] for s in splits[1:-1]]


def _woe(counts):
    total_bad=sum(b for g,b in counts)
    total_good=sum(g for g,b in counts)
    if not total_bad or not total_good:
        raise ValueError('IV 需要两类标签')
    active=sum(g+b>0 for g,b in counts)
    weights,parts=[],[]
    for g,b in counts:
        if g+b==0:
            weights.append(0.0)
            parts.append(0.0)
        else:
            p=(b+.5)/(total_bad+.5*active)
            q=(g+.5)/(total_good+.5*active)
            weights.append(math.log(p/q))
            parts.append((p-q)*weights[-1])
    return weights,parts


def _bins(counts,titles,weights,parts):
    active=[j for j,(g,b) in enumerate(counts) if g+b>0]
    hidden={j for j in active if _sensitive((sum(counts[j]),counts[j][1]))}
    if len(hidden)==1 and len(active)>1:
        hidden.add(min(set(active)-hidden,key=lambda j:(sum(counts[j]),j)))
    result=[]
    for j in active:
        g,b=counts[j]
        row=dict(label=titles[j],suppressed=j in hidden)
        if j in hidden:
            row.update(n=None,events=None,rate=None,woe=None,iv=None)
        else:
            row.update(n=g+b,events=b,rate=b/(g+b),woe=weights[j],iv=parts[j])
        result.append(row)
    return result


def _rank_vector(column,sample):
    """Sample rank correlation screening. Missing values receive mean rank."""
    found=sorted((column[i],j) for j,i in enumerate(sample) if not math.isnan(column[i]))
    ranks=[0.]*len(sample)
    a=0
    while a<len(found):
        b=a+1
        while b<len(found) and found[a][0]==found[b][0]:
            b+=1
        center=(a+b-len(found))*.5
        for _,j in found[a:b]:
            ranks[j]=center
        a=b
    length=math.sqrt(math.sumprod(ranks,ranks))
    return [x/length for x in ranks] if length else None


def _clip(x,lo,hi):
    if lo is not None and x<lo:
        return lo
    if hi is not None and x>hi:
        return hi
    return x


def _numeric_fit(column,y,rule,k,sample):
    special=set(_numbers(rule.get('special',[])))
    if special:
        column=array('d',(math.nan if x in special else x for x in column))
    ordered=sorted(x for x in column if not math.isnan(x))

    def cap(key):
        q=rule.get(key+'_q')
        v=rule.get(key)
        if q is None:
            return None if v is None else _number(v)
        if v is not None or not 0<=_number(q)<=1 or not ordered:
            raise ValueError('盖帽请选择常数或 0 到 1 之间的分位点')
        return _quantile(ordered,q)

    lo,hi=cap('lower'),cap('upper')
    if lo is not None and hi is not None and lo>=hi:
        raise ValueError('下限必须小于上限')
    if lo is not None or hi is not None:
        column=array('d',(_clip(x,lo,hi) for x in column))
        ordered=[_clip(x,lo,hi) for x in ordered]
    n=len(ordered)
    avg=math.fsum(ordered)/n if n else None
    std=math.sqrt(math.fsum((x-avg)**2 for x in ordered)/(n-1)) if n>1 else None
    freq=Counter(ordered)
    stats=dict(missing=len(y)-n,unique=len(freq),mode_rate=max(freq.values(),default=0)/n if n else None,
               mean=avg,std=std,cv=std/abs(avg) if std is not None and abs(avg)>1e-12 else None,
               min=ordered[0] if n else None,max=ordered[-1] if n else None)
    for key,q in zip(('p01','p05','p25','median','p75','p95','p99'),(.01,.05,.25,.50,.75,.95,.99)):
        stats[key]=_quantile(ordered,q)
    fill=rule.get('fill','missing')
    if fill in ('median','mean'):
        if not n:
            raise ValueError('全缺失特征无法按均值或中位数填充')
        fill=stats[fill]
    elif fill=='missing':
        fill=None
    else:
        fill=_number(fill)
        if fill!=_clip(fill,lo,hi):
            raise ValueError('填充值超出盖帽区间')
    if fill is not None and stats['missing']:
        column=array('d',(fill if math.isnan(x) else x for x in column))
        ordered=sorted(column)
    method=rule.get('method','quantile')
    if method not in ('quantile','width','tree','manual'):
        raise ValueError('未知分箱方式')
    cuts=_numbers(rule.get('cuts',[]))
    if cuts:
        if sorted(set(cuts))!=cuts:
            raise ValueError('切点应严格递增且不重复')
        method='manual'
    elif method=='manual':
        raise ValueError('请至少设置一个切点')
    elif method=='tree':
        cuts=_tree(column,y,ordered,k)
    elif method=='width':
        if ordered and ordered[-1]>ordered[0]:
            width=(ordered[-1]-ordered[0])/k
            cuts=sorted({ordered[0]+i*width for i in range(1,k) if ordered[0]+i*width<ordered[-1]})
    else:
        cuts=_equal_frequency(ordered,k)
    counts=[[0,0] for _ in range(len(cuts)+2)]
    for x,label in zip(column,y,strict=True):
        counts[-1 if math.isnan(x) else bisect_left(cuts,x)][label]+=1
    boundaries=['−∞',*[str(v) for v in cuts],'+∞']
    titles=[f'({x}, {z}]' if z!='+∞' else f'({x}, +∞)' for x,z in zip(boundaries,boundaries[1:])]
    titles.append('缺失')
    stats.update(cuts=cuts,method=method)
    spec=dict(kind='numeric',cuts=cuts,lower=lo,upper=hi,special=sorted(special),fill=fill)
    return stats,spec,counts,titles,_rank_vector(column,sample)


def _category_fit(column,mapping,overflow,y,rule,k):
    if (any(rule.get(key) is not None for key in ('lower','upper','lower_q','upper_q'))
            or rule.get('cuts') or rule.get('special') or rule.get('fill','missing')!='missing'):
        raise ValueError('类别特征仅支持缺失单箱与按频数合并')
    freq=Counter(column)
    missing=freq.pop(0,0)
    n=len(column)-missing
    stats={key:None for key in ('mean','std','cv','min','max','p01','p05','p25','median','p75','p95','p99')}
    stats.update(missing=missing,unique=len(freq),mode_rate=max(freq.values(),default=0)/n if n else None,
                 cuts=[],method='frequency',overflow=overflow)
    order=sorted(mapping.values(),key=lambda code:(-freq[code],code))
    aliases={f'C{idx+1:02d}':code for idx,code in enumerate(order)}
    custom=rule.get('groups')
    if custom is not None:
        if (not isinstance(custom,list) or not 1<=len(custom)<=20 or overflow or len(order)>20
                or any(not isinstance(group,list) or not group for group in custom)):
            raise ValueError('类别合并仅适用于 1 至 20 类的字段')
        flat=[v for group in custom for v in group]
        if any(not isinstance(v,str) for v in flat) or sorted(flat)!=sorted(aliases):
            raise ValueError('类别别名必须完整覆盖且不可重复')
        code_bins={aliases[v]:i for i,group in enumerate(custom) for v in group}
        titles=[' + '.join(group) for group in custom]
    else:
        take=k if len(order)<=k else k-1
        code_bins={v:min(i,take) for i,v in enumerate(order)}
        titles=list(aliases)[:take]
        if len(order)>k:
            titles.append('其他类别')
    if overflow:
        code_bins[4097]=len(titles)-1
    titles.append('缺失')
    code_bins[0]=len(titles)-1
    counts=[[0,0] for _ in titles]
    for x,label in zip(column,y,strict=True):
        counts[code_bins[x]][label]+=1
    spec=dict(kind='category',mapping={_token(v):code_bins[code] for v,code in mapping.items()},
              missing_bin=code_bins[0])
    return stats,spec,counts,titles,None


def analyze(folder,rules=None,progress=None):
    """Train-only WOE, IV, descriptive summaries and a JSON-safe transform."""
    if rules is None:
        rules={}
    if not isinstance(rules,dict):
        raise ValueError('特征规则应按字段名组织')
    digest,names,columns,maps,flags,y=_read_training(folder,progress)
    if not set(rules)<=set(names):
        raise ValueError('特征规则含不可用字段')
    rng=random.Random(42)
    sample=sorted(rng.sample(range(len(y)),min(2000,len(y))))
    pipeline=dict(version=1,train_digest=digest,features={})
    rows=[]
    vectors=[]
    accepted={'fill','special','lower','upper','lower_q','upper_q','method','cuts','max_bins','groups'}
    for j,name in enumerate(names):
        _notify(progress,0.22+.73*j/len(names),f'计算训练特征 {j+1}/{len(names)}')
        rule=rules.get(name,{})
        if not isinstance(rule,dict) or not set(rule)<=accepted:
            raise ValueError('不支持的特征参数')
        k=rule.get('max_bins',10)
        if type(k) is not int or not 2<=k<=20:
            raise ValueError('自动分箱数应为 2 到 20 的整数')
        if maps[j] is None:
            if 'groups' in rule:
                raise ValueError('数值字段不接受类别合并')
            stats,spec,counts,titles,ranks=_numeric_fit(columns[j],y,rule,k,sample)
        else:
            stats,spec,counts,titles,ranks=_category_fit(columns[j],maps[j],flags[j],y,rule,k)
        vectors.append(ranks)
        if sum(map(sum,counts))!=len(y):
            raise ValueError('特征分箱未覆盖完整训练数据')
        weights,parts=_woe(counts)
        iv=math.fsum(parts)
        spec['weights']=weights
        spec['counts']=[sum(c) for c in counts]
        spec['usable']=not flags[j] and sum(c>0 for c in spec['counts'])>1
        pipeline['features'][name]=spec
        bins=_bins(counts,titles,weights,parts)
        missing_rate=stats['missing']/len(y)
        warnings=[]
        if not spec['usable']:
            warnings.append('类别数过多' if flags[j] else '特征仅有一个有效分箱')
        if iv>=.5:
            warnings.append('高 IV，请复核可得时点与标签穿越')
        elif iv<.02:
            warnings.append('训练 IV 较低，请复核业务意义')
        if missing_rate>=.5:
            warnings.append('训练缺失率达到 50%')
        if any(row['suppressed'] for row in bins):
            warnings.append('稀疏箱及必要互补箱的明细已隐藏')
        advice='剔除' if not spec['usable'] else ('观察' if warnings else '保留')
        rows.append(dict(name=name,kind=spec['kind'],n=len(y),missing_rate=missing_rate,
                         iv=iv,bins=bins,related=[],recommendation=advice,warnings=warnings,
                         usable=spec['usable'],correlation_n=len(sample),**stats))
    for j,u in enumerate(vectors):
        if j%10==0:
            _notify(progress,.95+.05*j/len(names),'检查训练段秩相关')
        if not u:
            continue
        for i in range(j):
            if vectors[i] is None:
                continue
            rho=max(-1.,min(1.,math.sumprod(u,vectors[i])))
            if abs(rho)>=.7:
                rows[i]['related'].append(dict(name=names[j],rho=rho))
                rows[j]['related'].append(dict(name=names[i],rho=rho))
    for feature in rows:
        feature['related']=sorted(feature['related'],key=lambda item:-abs(item['rho']))[:5]
        if feature['related']:
            feature['warnings'].append('训练样本秩相关绝对值达到 0.7，请复核冗余')
            if feature['recommendation']=='保留':
                feature['recommendation']='观察'
    _notify(progress,1,'训练特征分析完成')
    return rows,pipeline


def analyze_one(folder,name,rule,progress=None):
    """Fit exactly one feature on the training partition.

    This is the feature-level boundary used by rule adjustments.  It does not
    refit, rewrite or re-evaluate any other feature's rules or statistics.
    """
    digest,names,columns,maps,flags,y=_read_training(folder,progress)
    if name not in names:
        raise ValueError('特征不在训练字段中')
    accepted={'fill','special','lower','upper','lower_q','upper_q','method','cuts','max_bins','groups'}
    if not isinstance(rule,dict) or set(rule)-accepted:
        raise ValueError('不支持的特征参数')
    j=names.index(name)
    rng=random.Random(42)
    sample=sorted(rng.sample(range(len(y)),min(2000,len(y))))
    k=rule.get('max_bins',10)
    if type(k) is not int or not 2<=k<=20:
        raise ValueError('自动分箱数应为 2 到 20 的整数')
    _notify(progress,.1,f'计算当前特征 {name}')
    if maps[j] is None:
        if 'groups' in rule:
            raise ValueError('数值字段不接受类别合并')
        stats,spec,counts,titles,ranks=_numeric_fit(columns[j],y,rule,k,sample)
    else:
        stats,spec,counts,titles,ranks=_category_fit(columns[j],maps[j],flags[j],y,rule,k)
    if sum(map(sum,counts))!=len(y):
        raise ValueError('特征分箱未覆盖完整训练数据')
    weights,parts=_woe(counts)
    iv=math.fsum(parts)
    totals=[sum(c) for c in counts]
    spec.update(weights=weights,counts=totals,
                usable=not flags[j] and sum(c>0 for c in totals)>1)
    bins=_bins(counts,titles,weights,parts)
    missing_rate=stats['missing']/len(y)
    warnings=[]
    if not spec['usable']:
        warnings.append('类别数过多' if flags[j] else '特征仅有一个有效分箱')
    if iv>=.5:
        warnings.append('高 IV，请复核可得时点与标签穿越')
    elif iv<.02:
        warnings.append('训练 IV 较低，请复核业务意义')
    if missing_rate>=.5:
        warnings.append('训练缺失率达到 50%')
    if any(row['suppressed'] for row in bins):
        warnings.append('稀疏箱及必要互补箱的明细已隐藏')
    advice='剔除' if not spec['usable'] else ('观察' if warnings else '保留')
    row=dict(name=name,kind=spec['kind'],n=len(y),missing_rate=missing_rate,
             iv=iv,bins=bins,related=[],recommendation=advice,warnings=warnings,
             usable=spec['usable'],correlation_n=len(sample),**stats)
    _notify(progress,1,f'当前特征 {name} 已更新')
    return row,spec,digest


def _encoder(spec):
    weights=spec['weights']
    if spec['kind']=='category':
        mapping=spec['mapping']
        missing=weights[spec['missing_bin']]
        def category(value):
            if value.lower() in _MISSING:
                return missing
            index=mapping.get(_token(value))
            return 0. if index is None else weights[index]
        return category
    if spec['kind']!='numeric':
        raise ValueError('转换版本不可识别')
    lo,hi,fill=spec['lower'],spec['upper'],spec['fill']
    special=set(spec['special'])
    cuts=spec['cuts']
    def numeric(value):
        x=_numeric(value)
        if math.isnan(x) or x in special:
            if fill is None:
                return weights[-1]
            x=fill
        else:
            x=_clip(x,lo,hi)
        return weights[bisect_left(cuts,x)]
    return numeric


def transform(folder,part,pipeline,selected,progress=None):
    """Apply an existing transform. Never refit or silently substitute missing fields."""
    if (not isinstance(selected,(tuple,list)) or not selected or
            any(not isinstance(c,str) for c in selected) or len(selected)!=len(set(selected))):
        raise ValueError('请至少选择一个不重复的可用特征')
    if (not isinstance(pipeline,dict) or pipeline.get('version')!=1
            or not isinstance(pipeline.get('features'),dict)):
        raise ValueError('缺少有效的特征管线')
    specs=pipeline['features']
    with _partition(folder,part) as (meta,reader):
        if meta['train_digest']!=pipeline.get('train_digest'):
            raise ValueError('训练快照与转换管线不匹配')
        names=list(meta['kinds'])
        if any(c not in names or c not in specs or not specs[c].get('usable')
               or specs[c].get('kind')!=meta['kinds'][c] for c in selected):
            raise ValueError('选中字段缺失、类型错误或被禁止入模')
        x={c:array('d') for c in selected}
        codecs=[(names.index(c)+3,_encoder(specs[c]),x[c].append) for c in selected]
        labels=bytearray()
        months=[] if meta['dated'] else None
        for i,row in enumerate(reader):
            if i%8192==0:
                _notify(progress,i/meta['n'],'应用冻结的特征转换')
            labels.append(int(row[0]))
            if months is not None:
                months.append(row[1])
            for idx,encode,append in codecs:
                append(encode(row[idx]))
        if len(labels)!=meta['n']:
            raise ValueError('分区记录数不一致')
        _notify(progress,1,'特征转换完成')
        return x,labels,months
