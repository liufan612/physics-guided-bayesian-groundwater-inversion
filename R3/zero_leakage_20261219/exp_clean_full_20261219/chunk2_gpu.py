"""Start after Case 160 releases the GPU. Only time SVI and run the guide study."""
from m1 import *
import contextlib,runpy
import warm50,guide_batch

def main():
    assert not torch.cuda.is_initialized()
    note('Waiting for Case 160 to exit (no CUDA context)')
    pid=js(M1/'160'/'protocol.json')['pid']
    while not (M1/'160'/'mcmc_metrics.json').exists():
        guide_batch.time_limit()
        time.sleep(.25)
    while True:
        query=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],encoding='utf-8',errors='replace')
        if not any(line.split(',')[0].strip()==str(pid) for line in query.splitlines()):
            if not (M1/'160'/'mcmc_metrics.json').is_file():raise RuntimeError('Incomplete NUTS')
            break
        time.sleep(.2)
    gpu_check()
    if not (M1/'50'/'svi_warm_timing.json').exists():
        note('begin standalone timing block')
        with open('warm50.log','w',encoding='utf8') as file,contextlib.redirect_stdout(file):
            runpy.run_path('warm50.py',run_name='__main__')
        note('warm seconds',js(M1/'50'/'svi_warm_timing.json')['warm_svi_wall_seconds'])
    gpu_check()
    note('begin guides')
    start=time.perf_counter()
    sys.argv=['guides.py','--batched']
    try:
        with open('guides.log','a',encoding='utf8') as file,contextlib.redirect_stdout(file):
            runpy.run_path('guides.py',run_name='__main__')
    except TimeoutError:
        note('Stopped at the time limit. Verified batches retained.')
        write('checks/chunk2_paused.json',dict(stage='guides',elapsed_s=time.perf_counter()-start))
        return
    write('checks/exit_guides.json',dict(cmd='guides.py --batched',elapsed_s=time.perf_counter()-start,returncode=0))
    note('guides complete')

if __name__=='__main__':main()
