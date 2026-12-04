"""Получение только закреплённого upstream; не перезаписывает пользовательские изменения."""
from pathlib import Path
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parent
REV='30922c4100992a245a23103a790ad737ea8ede4c'
URL='https://github.com/On-Point-RND/transformer-architecture-generalization.git'
if __name__=='__main__':
    p=ROOT/'upstream'
    if (p/'.git').exists():
        rev=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
        if rev!=REV:raise SystemExit(f'Existing upstream revision {rev}; expected {REV}; refusing to overwrite')
    else:
        if p.exists() and any(p.iterdir()):raise SystemExit('Existing nonempty upstream; refusing to overwrite')
        # Не оставляем наполовину скачанный submodule при сетевой ошибке.
        with tempfile.TemporaryDirectory(prefix='.upstream-',dir=ROOT) as temp:
            stage=Path(temp)/'repo';stage.mkdir()
            subprocess.run(['git','-C',str(stage),'init'],check=True)
            subprocess.run(['git','-C',str(stage),'fetch','--depth=1',URL,REV],check=True)
            subprocess.run(['git','-C',str(stage),'checkout','--detach','FETCH_HEAD'],check=True)
            rev=subprocess.check_output(['git','-C',str(stage),'rev-parse','HEAD'],text=True).strip()
            if rev!=REV:raise SystemExit('Unexpected upstream commit')
            if p.exists():p.rmdir()
            stage.rename(p)
    print('Upstream:',REV)
