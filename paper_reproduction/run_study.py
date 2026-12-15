"""Resume-capable CPU reproduction driver for the published experiment design."""
from pathlib import Path
import argparse,os,sys,subprocess,json
from study_paths import ARTIFACT as ROOT, DATA, WORK, OUTPUT
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=['smoke','lean','paper'],default='lean')
    p.add_argument('--dataset',choices=['all','ml-100k','ml-1m','bookcrossing_case'],default='all')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--first-split',action='store_true')
    p.add_argument('--include-reconstruction',action='store_true',help='Include separately trained AutoRec and AEMC-NE in lean profile.')
    p.add_argument('--include-ordinal-controls',action='store_true',help='In lean profile, additionally train local independent autoregressive comparator.')
    p.add_argument("--all-ordinal-treatments", action="store_true",
                   help="Fit the two fixed-mean laws for all three point treatments.")
    q=p.parse_args();env=os.environ.copy()
    env['PYTHONPATH']=str(ROOT)+os.pathsep+env.get('PYTHONPATH','')
    for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:env[name]=str(q.threads)
    def run(fn,*args,extra=None):
        e=env.copy();e.update(extra or {})
        subprocess.run([sys.executable,str(ROOT/'scripts'/fn),*map(str,args)],cwd=ROOT,env=e,check=True)
    if q.profile=='smoke':
        subprocess.run([sys.executable,str(ROOT/'tests/smoke.py')],cwd=ROOT,env=env,check=True);return
    datasets=['ml-100k','ml-1m','bookcrossing_case'] if q.dataset=='all' else [q.dataset]
    full=q.profile=='paper';include=full or q.include_reconstruction
    ordinal_flags = ["--all-treatments"] if q.all_ordinal_treatments else []
    for ds in datasets:
        file=DATA/ds/('u.data' if ds=='ml-100k' else 'ratings.dat' if ds=='ml-1m' else 'ratings.tsv')
        if not file.exists():raise SystemExit(f'Missing {file.relative_to(ROOT)}. Run python download_data.py or prepare the exact data manually.')
        seeds=[9301,9302,9303] if ds=='bookcrossing_case' else [9101,9102,9103,9104,9105]
        if q.first_split: seeds=seeds[:1]
        for split in seeds:
            if full and ds!='bookcrossing_case':
                run('run_fresh.py',ds,split,'--threads',q.threads,'--train-only','--methods','anchor,full,mlp,boost,als')
                for k in ['autorec','aemc']:
                    recover=str(WORK/'recovery'/f'{ds}_{split}_primary_{k}')
                    run('run_fresh.py',ds,split,'--threads',q.threads,'--train-only','--methods',k,extra={'BHE_BASELINE_RECOVERY_DIR':recover})
                run('collect_fresh.py','--dataset',ds,'--split',split,'--phase','primary','--threads',q.threads)
                run('prob_compare.py',ds,split,'--threads',q.threads)
            controls=['anchor','mlp','boost','als']+(['full'] if full else [])+(['autorec','aemc'] if include else [])
            args=['--threads',q.threads,'--controls',','.join(controls)]
            if full and split==9101:args+=['--seedcheck']
            run('lean_round2.py',ds,split,*args)
            run('round2_prob.py','--dataset',ds,'--split',split,'--phase','primary',*ordinal_flags)
            if (full or q.include_ordinal_controls) and (ds!='ml-1m' or split in [9101,9102]):
                run('nade_control.py',ds,split,'--threads',q.threads)
        if ds!='bookcrossing_case' and not q.first_split:
            # Refit is an additional treatment, not a new random split.
            controls=['anchor','als']+(['full'] if full else [])+(['autorec','aemc'] if include else [])
            if full:
                run('run_fresh.py',ds,9101,'--phase','refit','--threads',q.threads,'--train-only','--methods','anchor,full,als')
                for k in ['autorec','aemc']:
                    recover=str(WORK/'recovery'/f'{ds}_9101_refit_{k}')
                    run('run_fresh.py',ds,9101,'--phase','refit','--threads',q.threads,'--train-only','--methods',k,extra={'BHE_BASELINE_RECOVERY_DIR':recover})
                run('collect_fresh.py','--dataset',ds,'--split',9101,'--phase','refit','--threads',q.threads)
            elif include:
                # Lean + independent baselines: first freeze the Primary selections
                # in the canonical baseline driver to preserve Refit budgets.
                for k in ['autorec','aemc']:
                    dest=WORK/'runs'/ds/'9101/primary'/(k+'.pt')
                    src=WORK/'round2_runs'/ds/'9101/primary'/(k+'.pt')
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if not dest.exists():
                        import shutil;shutil.copy2(src,dest)
                    recover=str(WORK/'recovery'/f'{ds}_9101_refit_{k}')
                    run('run_fresh.py',ds,9101,'--phase','refit','--threads',q.threads,'--train-only','--methods',k,extra={'BHE_BASELINE_RECOVERY_DIR':recover})
            run('lean_round2.py',ds,9101,'--phase','refit','--threads',q.threads,'--controls',','.join(controls))
            run('round2_prob.py','--dataset',ds,'--split',9101,'--phase','refit',*ordinal_flags)
            if full:
                run('lean_round2.py',ds,9201,'--threads',q.threads,'--controls','anchor,full,mlp,boost,als')
                run('round2_prob.py','--dataset',ds,'--split',9201,'--phase','primary',*ordinal_flags)
                run('nade_control.py',ds,9101,'--wide','--threads',q.threads)
                run('lean_inference_audit.py',ds,'--threads',2)
            if full:run('lean_seed_extension.py','--dataset',ds,'--threads',q.threads)
            if full and ds=='ml-100k':
                run('run_fresh.py',ds,9101,'--threads',q.threads,'--train-only','--methods','no_kernel,no_factor,fixed_radii,decoder,unaligned,nested,one_member,no_proposal,fixed_gate,clip,sigmoid,linear,seed29')
                run('additional_controls.py',ds,9101,'--threads',q.threads,'--methods','svdpp,biasmf,bmc')
                run('collect_fresh.py','--dataset',ds,'--split',9101,'--phase','primary','--threads',q.threads)
                for split in seeds:run('ordinal_factor_control.py',split)
                run('width_sensitivity.py','--threads',q.threads)
    if full and not q.first_split:
        run('anchor_sensitivity.py')
        if 'ml-1m' in datasets:run('shape_budget.py')
    run('rounding_actions.py')
if __name__=='__main__':main()
