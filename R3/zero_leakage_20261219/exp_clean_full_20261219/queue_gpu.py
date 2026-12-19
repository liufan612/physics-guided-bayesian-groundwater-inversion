from base import *
import datetime
stages={'m1':'m1.py','replay':'replay.py','guides':'guides.py','timing':'modern.py timing',
        'paired':'sweep.py paired','archived':'modern.py archived','classical':'classical.py','modern':'modern.py modern','sweep':'sweep.py run'}
def monitor():
    snap=D/'checks/gpu_observations.csv'
    with snap.open('a',encoding='utf8',newline='') as handle:
        wr=csv.writer(handle)
        if handle.tell()==0:wr.writerow(['time','pid','image'])
        while True:
            log=(D/'m1.log').read_bytes().replace(b'\x00',b'').decode('utf8',errors='ignore')
            if 'M1 inference complete' in log:
                time.sleep(6)
                assert all((D/f'm1/{i}/mcmc_metrics.json').exists() for i in REPS)
                return
            if (D/'m1.err').stat().st_size>0 and 'Traceback' in str((D/'m1.err').read_bytes().replace(b'\x00',b'')):
                raise RuntimeError('m1.py')
            dis=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,encoding='utf8',errors='replace')
            for line in dis.stdout.splitlines():
                if ',' in line:wr.writerow([datetime.datetime.now().isoformat(timespec='seconds'),*line.split(',',1)])
            handle.flush()
            time.sleep(45)
def run(names):
    for name in names:
        cmd=stages[name]
        note('begin',name)
        start=time.time()
        with open(name+'.log','ab',buffering=0) as out,open(name+'.err','ab',buffering=0) as err:
            p=subprocess.run([sys.executable,'-B','-u',*cmd.split()],stdout=out,stderr=err,cwd=D)
        write('checks/exit_'+name+'.json',dict(cmd=cmd,returncode=p.returncode,elapsed_s=time.time()-start))
        note('end',name,p.returncode)
        if name=='m1' and p.returncode:raise RuntimeError('M1 incomplete')
if __name__=='__main__':
    if sys.argv[1:] == ['after_m1']:
        monitor()
        run(list(stages)[1:])
    else:run(sys.argv[1:] or list(stages))
