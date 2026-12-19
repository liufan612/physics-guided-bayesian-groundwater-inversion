from base import *
import traceback,gc
def wait_ready():
    while not (D/'m2/idw_timing.json').is_file():
        if any(f.exists() and f.stat().st_size>4 and b'Traceback' in f.read_bytes().replace(b'\0',b'') for f in (D/'chunk3a_guides.err',D/'chunk3a_timing.err')):
            note('previous job stopped, proceeding independently')
            break
        time.sleep(1)
    time.sleep(1)
def work(job):
    if job=='constant':
        from chunk3a_constant import constant
        constant()
    elif job=='archive':
        import modern
        modern.archived()
    elif job=='classical':
        import classical
        classical.main()
    elif job=='modern':
        import chunk3a_modern
        chunk3a_modern.run()
    else:raise ValueError(job)
if __name__=='__main__':
    jobs=sys.argv[1:]
    if not jobs: 
        wait_ready()
        jobs=['constant','archive','classical','modern']
    for job in jobs:
        t=time.perf_counter()
        note('starting',job)
        try:
            work(job)
            res='ok'
        except Exception:
            res=traceback.format_exc()
            note(res)
        gc.collect()
        if 'torch' in sys.modules:sys.modules['torch'].cuda.empty_cache()
        elapsed=time.perf_counter()-t
        write(f'checks/chunk3a_{job}.json',dict(job=job,status=res,elapsed=elapsed))
        note('end',job,res=='ok',elapsed)

