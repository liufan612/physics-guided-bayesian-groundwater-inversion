from base import *
stages=['benchmark','classical','draws','modern','sweep']
def ready(names):
    for n in names:
        while not (D/f'checks/exit_{n}.json').exists():time.sleep(20)
        if js(D/f'checks/exit_{n}.json')['returncode']!=0:note('check GPU stage',n);return False
    return True
def main():
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    for name in sys.argv[1:] or stages:
        req={'benchmark':['guides','replay'],'classical':['classical'],'draws':['paired'],'modern':['modern'],'sweep':['sweep']}
        if name in stages and not ready(req[name]):continue
        note('begin',name)
        start=time.time()
        with open('mf6_'+name+'.log','ab',buffering=0) as out,open('mf6_'+name+'.err','ab',buffering=0) as err:
            p=subprocess.run([sys.executable,'-B','-u','physical.py',name,'4'],cwd=D,stdout=out,stderr=err)
        note('end',name,p.returncode)
        write('checks/mf6_exit_'+name+'.json',dict(returncode=p.returncode,elapsed_s=time.time()-start))
if __name__=='__main__':
    if sys.argv[1:]==['--wait']:
        sys.argv.pop()
        while not (D/'checks/exit_modern.json').exists():time.sleep(30)
    main()
