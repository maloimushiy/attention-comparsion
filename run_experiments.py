"""Последовательно запускает компактное исследование и Issues #2, #5, #6."""
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ('mqar', 'kv_overwrite', 'state_tracking', 'selective_count')


def child_environment():
    """Пути импорта дочерних процессов, без изменения окружения launcher."""
    env = os.environ.copy()
    paths = [str(ROOT), str(ROOT / 'overnight')]
    paths.extend(p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p)
    env['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(paths))
    return env


def run_command(cmd):
    return subprocess.run(cmd, cwd=ROOT, env=child_environment())


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', default='gpu', help='Метка машины, например rtx3060, rtx4090, a100')
    p.add_argument('--batch-size', '--batch', type=int, default=16, help='Общий batch size (по умолчанию 16)')
    p.add_argument('--seeds', default='73,101,137', help='Seed для всех экспериментов через запятую (по умолчанию три)')
    p.add_argument('--tasks', default='mqar', help='Задачи основного сравнения через запятую (по умолчанию MQAR)')
    p.add_argument('--skip-tests', action='store_true', help='Пропустить общий pytest после успешной проверки')
    p.add_argument('--dry-run', action='store_true', help='Вывести команды без выполнения')
    a = p.parse_args(argv)
    try:
        a.seeds = ','.join(str(int(s)) for s in a.seeds.split(','))
    except ValueError:
        p.error('Seed должны быть целыми числами через запятую')
    seeds = a.seeds.split(',')
    tasks = a.tasks.split(',')
    if a.batch_size < 1 or len(set(seeds)) != len(seeds) or any(int(s) < 0 for s in seeds):
        p.error('Batch size должен быть положительным, seed — уникальными неотрицательными числами')
    if not set(tasks).issubset(TASKS) or len(set(tasks)) != len(tasks):
        p.error('Неизвестные или повторяющиеся задачи')
    if not a.label or a.label in ('.', '..') or any(not (c.isascii() and (c.isalnum() or c in '-_.')) for c in a.label):
        p.error('Метка должна содержать только ASCII-буквы, цифры, дефис, точку или подчёркивание')
    return a


def commands(a):
    py = [sys.executable, '-u']
    common = ['--device', 'cuda', '--label', a.label, '--batch-size', str(a.batch_size)]
    seeds = a.seeds.split(',')
    return [
        ('Upstream', [*py, 'setup_upstream.py']),
        ('Основное сравнение', [*py, 'run_all.py', *common, '--profile', 'full',
            '--mqar-source', 'upstream', '--tasks', a.tasks, '--seeds', a.seeds,
            '--no-state-sweep', '--no-legacy', '--no-long-eval', '--resume',
            *(['--skip-tests'] if a.skip_tests else [])]),
        ('Issue #2 — GDN', [*py, 'run_gdn.py', *common, '--mqar-source', 'upstream', '--seeds', a.seeds]),
        *((f'Issue #5 — KV heads (seed={seed})', [*py, 'run_kv_heads.py', *common, '--seed', seed]) for seed in seeds),
        *((f'Issue #6 — MLA (seed={seed})', [*py, 'run_mla.py', *common, '--seed', seed]) for seed in seeds),
    ]


def main(argv=None):
    a = parse_args(argv)
    n = len(a.seeds.split(','))
    print(f'План: {(13 * len(a.tasks.split(",")) + 2 + 3 + 3) * n} обучений, batch={a.batch_size}.', flush=True)
    plan = commands(a)
    for i, (name, cmd) in enumerate(plan, 1):
        print(f'[{i}/{len(plan)}] {name}: {shlex.join(cmd)}', flush=True)
        if a.dry_run:
            continue
        result = run_command(cmd)
        if result.returncode:
            print(f'Этап {name} завершился с кодом {result.returncode}; следующие этапы не запущены.', file=sys.stderr, flush=True)
            return result.returncode if result.returncode > 0 else 128 - result.returncode
    if not a.dry_run:
        print('Все команды завершены. Отчёты: results/lab, results/gdn, results/kv_heads, results/mla. Проверьте failures.csv в основном отчёте на OOM/ошибки.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
