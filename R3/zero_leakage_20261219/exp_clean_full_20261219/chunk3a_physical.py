"""Use only the Module 2 constant, common modern, guide and classical outputs."""
import physical as ph
from design import *
from concurrent.futures import ThreadPoolExecutor
def constant():
    data=js('m2/constant.json')
    assert len(data)==180
    for i in TEST:ph.template(i)
    def one(row):
        path=Path(row['fields'])
        i=row['case_id']
        v=npz(path)
        tag=f'{i}_{path.stem}'
        h,r=ph.launch(tag,i,v['logk_mean'],'constant')
        dest=ph.P/f'heads/constant/{tag}.npz'
        save(dest,mf6_head=h,mf6_error=h-ph.template(i)[1]['head_true'],logk_mean=v['logk_mean'])
        r.update(fields=source(path),physical=source(dest),head_to_mf6_rmse=metrics(h,v['head_mean'])[0])
        return r
    result=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for item in pool.map(one,data,buffersize=8):
            result.append(item)
            if len(result)%15==0:note('constant MF6',len(result))
    assert len({x['workspace'] for x in result})==180
    write('physical/constant.json',result);table('physical/constant.csv',result)
def modern_live():
    files=[(D/f'm2/fits/{key}_{i}.npz',i) for i in TEST for key in ('es_mda','randomized_map','vidgp')]
    pending=dict(files)
    results={}
    while pending:
        for path,i in list(pending.items()):
            if not path.exists():continue
            v=npz(path)
            tag=f'{i}_{path.stem}'
            h,r=ph.launch(tag,i,v['logk_mean'],'modern')
            dest=ph.P/f'heads/modern/{tag}.npz'
            save(dest,mf6_head=h,mf6_error=h-ph.template(i)[1]['head_true'],logk_mean=v['logk_mean'])
            r.update(fields=source(path),physical=source(dest),head_to_mf6_rmse=metrics(h,v['head_mean'])[0])
            results[path]=r
            del pending[path]
            note('modern MF6',len(results),path.stem,r['mf6_rmse'])
        if pending:
            if (D/'checks/chunk3a_modern.json').exists() and js('checks/chunk3a_modern.json')['status']!='ok':raise RuntimeError('check modern')
            time.sleep(1)
    data=[results[p] for p,i in files]
    assert len({r['workspace'] for r in data})==45
    write('physical/modern.json',data);table('physical/modern.csv',data)
if __name__=='__main__':
    for group in sys.argv[1:]:
        if group=='constant':constant()
        elif group=='modern':modern_live()
        elif group in ['benchmark','classical']:ph.mean_group(group,4)
        else:raise ValueError(group)


