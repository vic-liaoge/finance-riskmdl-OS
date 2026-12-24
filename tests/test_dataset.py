"""Regression tests using only in-memory-generated loan-like records."""
from array import array
from pathlib import Path
import csv
import json
import math
import tempfile
import unittest

from risk_os import dataset,features


class FrozenData(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.source=self.root/'source.csv'
        self.part=self.root/'split'
        self.part.mkdir()
        self.header=['customer_id','month','split_flag','target','x','channel','constant','duplicate']
        self.data=[[f'private-{i}',f'2025-{1+i//60:02d}-03','ABC'[i//120],i%2,
                    (i%13)-1,'category_'+str(i%3),42,(i%13)-1] for i in range(360)]
        self.cfg=dict(target='target',date='month',group='customer_id',flag='split_flag',
                      mode='flag',flag_map={'A':'train','B':'validation','C':'test'})
        self.write()

    def write(self):
        with self.source.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(self.header)
            w.writerows(self.data)

    def freeze(self,**cfg):
        return dataset.freeze(self.source,self.part,{**self.cfg,**cfg})

    def test_schema_and_strict_response(self):
        s=dataset.inspect_csv(self.source)
        self.assertEqual(s['suggested'],{k:self.cfg[k] for k in ('target','date','group','flag')})
        self.assertNotIn('n',s)
        self.assertEqual(dataset.inspect_csv(self.source,False)['n'],360)
        summary=self.freeze()
        self.assertEqual(set(summary['counts']),{'train','validation'})
        self.assertEqual(summary['profile']['n'],240)
        self.assertIsNone(summary['profile']['excluded'])
        self.assertEqual(summary['features'],self.header[4:])
        self.assertEqual(summary['profile']['types'],dict(numeric=3,category=1))
        self.assertNotIn('private-',(self.part/'train'/'data.csv').read_text())
        self.assertNotIn('category_',json.dumps(summary))

    def test_malformed_never_echoes_values(self):
        for data in ['x,X\n1,2\n','x,y\n1,private-1,3\n','<script>,x\n1,2\n',
                     'x,y\n1,\0\n','x,__proto__\n1,2\n','a,=x\n1,2\n',
                     'a,b\n','x,y\n1,"private-1\n']:
            self.source.write_text(data)
            with self.assertRaises(ValueError) as context:
                dataset.inspect_csv(self.source)
            self.assertNotIn('private-1',str(context.exception))

    def test_gb18030_and_delimiter(self):
        self.source.write_bytes('编号;目标;城市\n1;1;丙\n'.encode('gb18030'))
        result=dataset.inspect_csv(self.source)
        self.assertEqual(result['suggested']['target'],'目标')
        self.assertEqual(result['delimiter'],';')
        self.assertEqual(result['encoding'],'gb18030')

    def test_content_identity_preserves_duplicates_not_file_layout(self):
        self.source.write_bytes(b'x,y,z\n1,23,4\n12,3,4\n1,23,4\n')
        before = dataset.content_identity(self.source)
        self.source.write_bytes('\ufeffZ;y;X\r\n"4";3;12\r\n4;23;1\r\n4;23;1\r\n'.encode())
        self.assertEqual(before, dataset.content_identity(self.source))
        self.source.write_text('x,y,z\n1,23,4\n12,3,4\n')
        self.assertNotEqual(before, dataset.content_identity(self.source))
        self.source.write_text('x,y,z\n12,3,4\n12,3,4\n1,23,4\n')
        self.assertNotEqual(before, dataset.content_identity(self.source))

    def test_minimal_without_dates_and_grey(self):
        self.data[0][3]='grey'
        self.data[2][3]=''
        self.write()
        summary=dataset.freeze(self.source,self.part,dict(target='target',strict=False))
        self.assertEqual(summary['features'],self.header[4:])
        self.assertEqual(summary['profile']['excluded']['gray'],2)
        self.assertEqual(sum(s['n'] for s in summary['counts'].values()),358)
        self.assertEqual(summary['profile']['events'],180)
        self.assertIsNone(dataset.groups(self.part,'train'))
        rows,pipe=features.analyze(self.part)
        x,y,months=features.transform(self.part,'train',pipe,['x'])
        self.assertIsNone(months)
        self.assertEqual(len(y),rows[0]['n'])
        self.assertEqual(len(x['x']),len(y))

    def test_group_partition_ignores_input_order(self):
        self.data += [self.data[0],self.data[1]]
        self.write()
        first=self.freeze(mode='ratio',strict=False)
        self.data.reverse()
        self.write()
        second=dataset.freeze(self.source,self.root/'two',{**self.cfg,'mode':'ratio','strict':False})
        self.assertEqual(first,second)
        self.assertEqual(sum(len(set(dataset.groups(self.part,p))) for p in dataset.PARTS),360)
        self.assertEqual(first['profile']['customers'],360)

    def test_time_earliest_group_and_maturity(self):
        self.data[120][0]=self.data[0][0]
        self.data[240][0]=self.data[0][0]
        self.write()
        s=self.freeze(mode='time',train_end='202502',validation_end='202504',
                      window=1,cutoff='202506',strict=False)
        self.assertEqual(s['profile']['excluded'],dict(group_overlap=2,immature=180,gray=0))
        self.assertEqual([c['n'] for c in s['counts'].values()],[60,59,59])
        self.assertEqual(s['profile']['customers'],178)

    def test_bad_split_refused_without_writes(self):
        for config in [dict(mode='ratio',ratios=[75,15,15]),dict(flag_map={'A':'train'}),
                       dict(mode='time',train_end='202502',validation_end='202502'),
                       dict(mode='time',date=''),dict(group='month'),
                       dict(positive='0'),dict(window=6),dict(cutoff='202500')]:
            with self.assertRaises(ValueError):
                self.freeze(**config)
            self.assertFalse(list(self.part.iterdir()))
        self.data[121][0]=self.data[1][0]
        self.write()
        with self.assertRaises(ValueError):
            self.freeze()

    def test_atomic_cancel_and_no_overwrite(self):
        def cancel(fraction,message):
            if fraction>=.32:
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            dataset.freeze(self.source,self.part,self.cfg,cancel)
        self.assertFalse(list(self.part.iterdir()))
        self.assertFalse(list(self.root.glob('.freeze-*')))
        self.freeze()
        with self.assertRaises(ValueError):
            self.freeze()

    def test_dev_outputs_invariant_to_test_change(self):
        initial=self.freeze()
        rows,pipe=features.analyze(self.part)
        for row in self.data[240:]:
            row[3]=1-row[3]
            row[4]='invalid numeric token'
            row[5]='new category'
        self.write()
        changed=self.root/'changed'
        self.assertEqual(initial,dataset.freeze(self.source,changed,self.cfg))
        self.assertEqual((rows,pipe),features.analyze(changed))
        encoded,_,_=features.transform(changed,'test',pipe,['channel'])
        self.assertTrue(all(x==0 for x in encoded['channel']))
        with self.assertRaises(ValueError):
            features.transform(changed,'test',pipe,['x'])
        # No fallback to the source or to sealed files during development.
        self.source.unlink()
        (self.part/'test'/'data.csv').unlink()
        self.assertEqual((rows,pipe),features.analyze(self.part))
        features.transform(self.part,'validation',pipe,['x'])

    def test_feature_controls_and_replay(self):
        self.freeze()
        rules=dict(x=dict(lower=2,upper=8,cuts=[3,6],special=[-1],fill='median'),
                   channel=dict(groups=[['C01','C02'],['C03']]))
        rows,pipe=features.analyze(self.part,rules)
        self.assertEqual(rows[0]['min'],2)
        self.assertEqual(rows[0]['max'],8)
        self.assertEqual(rows[0]['missing'],10)
        self.assertEqual(rows[0]['cuts'],[3,6])
        self.assertEqual(len(rows[1]['bins']),2)
        self.assertFalse(rows[2]['usable'])
        self.assertNotIn('category_',json.dumps([rows,pipe],allow_nan=False))
        self.assertTrue(all(sum(s['counts'])==120 for s in pipe['features'].values()))
        copied=json.loads(json.dumps(pipe,sort_keys=True))
        x,y,m=features.transform(self.part,'train',copied,['channel','x'])
        self.assertEqual(list(x),['channel','x'])
        self.assertIsInstance(x['x'],array)
        self.assertIsInstance(y,bytearray)
        self.assertEqual(set(m),{'202501','202502'})
        weights=pipe['features']['x']['weights']
        self.assertEqual(x['x'][4],weights[0])  # 3 belongs in (−∞,3].
        self.assertEqual(x['x'][7],weights[1])
        self.assertEqual(x['x'][12],weights[2])
        self.assertTrue(all(math.isfinite(v) for values in x.values() for v in values))
        self.assertEqual(x['x'],features.transform(self.part,'train',pipe,['x'])[0]['x'])

    def test_iv_and_suppression(self):
        weights,parts=features._woe([[2,0],[0,2],[0,0]])
        self.assertAlmostEqual(weights[0],-math.log(5))
        self.assertAlmostEqual(sum(parts),4/3*math.log(5))
        self.assertEqual(weights[2],0)
        bins=features._bins([[20,20],[1,2],[50,30]],['a','b','c'],[0]*3,[0]*3)
        self.assertEqual([b['suppressed'] for b in bins],[True,True,False])
        self.assertIsNone(bins[1]['n'])
        with self.assertRaises(ValueError):
            features._woe([[1,0]])

    def test_automatic_bins_and_invalid_rules(self):
        self.freeze()
        for method in ('quantile','width','tree'):
            rows,p=features.analyze(self.part,{'x':dict(method=method,max_bins=4)})
            self.assertLessEqual(len(rows[0]['cuts']),3)
            self.assertEqual(sum(p['features']['x']['counts']),120)
            self.assertAlmostEqual(rows[0]['related'][0]['rho'],1)
        for rule in [{'x':dict(cuts=[2,2])},{'x':dict(cuts=[3,2])},
                     {'target':{}},{'x':dict(fill=math.nan)},{'x':dict(lower=3,upper=2)},
                     {'channel':dict(groups=[['C01']])},{'x':dict(lower_q=3)}]:
            with self.assertRaises(ValueError):
                features.analyze(self.part,rule)
        for selected in ([],['x','x'],['target'],['constant']):
            with self.assertRaises(ValueError):
                features.transform(self.part,'train',p,selected)

    def test_part_integrity_and_snapshot_mismatch(self):
        self.freeze()
        _,p=features.analyze(self.part)
        self.data[0][4]=100000
        self.write()
        dataset.freeze(self.source,self.root/'other',self.cfg)
        with self.assertRaises(ValueError):
            features.transform(self.root/'other','validation',p,['x'])
        (self.part/'train'/'data.csv').write_text('tampered')
        with self.assertRaises(ValueError):
            features.analyze(self.part)
        with self.assertRaises(ValueError):
            features.transform(self.part,'../train',p,['x'])


if __name__=='__main__':
    unittest.main()
