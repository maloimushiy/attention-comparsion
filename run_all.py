"""Одна команда: тесты, бенчмарки, оценка качества и отчёты."""
import os
import sys
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    os.chdir(ROOT)
    args=sys.argv[1:];tests_only='--tests-only' in args;skip='--skip-tests' in args
    args=[a for a in args if a not in ('--tests-only','--skip-tests')]
    if tests_only and skip:raise SystemExit('Choose --tests-only or --skip-tests, not both')
    if '--device' in args and args[args.index('--device')+1]=='cuda':
        import torch
        if not torch.cuda.is_available():raise SystemExit('CUDA requested but unavailable')
    if '--help' in args:
        print('Дополнительно: --tests-only, --skip-tests. По умолчанию тесты запускаются перед экспериментами.')
    elif not skip:
        env=dict(os.environ);env.setdefault('OMP_NUM_THREADS','2');env.setdefault('MKL_NUM_THREADS','2')
        # Явный CPU режим не требует FLA/Triton, даже на машине с GPU.
        if '--device' in args and args[args.index('--device')+1]=='cpu':env['CUDA_VISIBLE_DEVICES']=''
        subprocess.run([sys.executable,'-m','pytest','-v','-ra','--durations=10','tests'],cwd=ROOT,env=env,check=True)
        if tests_only:sys.exit(0)
    from attention_lab.bench import main
    sys.exit(main(args))
