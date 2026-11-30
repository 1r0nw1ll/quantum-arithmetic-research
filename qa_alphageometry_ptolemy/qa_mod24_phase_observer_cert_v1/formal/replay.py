#!/usr/bin/env python3
"""Replay the pinned Lean core. Missing toolchain is NOT_RUN, never PASS."""
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--lean');p.add_argument('--output',type=Path);a=p.parse_args()
 root=Path(__file__).resolve().parent
 lean=a.lean or os.environ.get('QA_LEAN_EXECUTABLE') or shutil.which('lean')
 if not lean:
  result={'status':'NOT_RUN','reason':'Lean executable unavailable'};code=2
 else:
  version=subprocess.check_output([lean,'--version'],text=True).strip()
  if 'version 4.19.0,' not in version:result={'status':'FAIL','reason':'Expected pinned Lean 4.19.0','observed':version};code=1
  else:
   run=subprocess.run([lean,str(root/'PhaseObserver24.lean')],capture_output=True,text=True,timeout=300)
   ok=run.returncode==0 and 'sorryAx' not in run.stdout+run.stderr and 'error:' not in run.stdout+run.stderr
   result={'status':'PASS_LEAN' if ok else 'FAIL','version':version,'returncode':run.returncode,'source_sha256':hashlib.sha256((root/'PhaseObserver24.lean').read_bytes()).hexdigest(),'axiom_audit':run.stdout,'stderr':run.stderr,'native_decision_dependency':'Lean.ofReduceBool'};code=0 if ok else 1
 if a.output:a.output.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result));return code
if __name__=='__main__':raise SystemExit(main())
