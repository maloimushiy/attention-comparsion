import os
import subprocess
import sys

import pytest

import run_experiments as runner


def value(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_commands_share_parameters():
    a = runner.parse_args(['--batch-size', '8', '--label', 'a100', '--seeds', '101,137', '--tasks', 'mqar,kv_overwrite'])
    plan = runner.commands(a)
    assert [cmd[2] for _, cmd in plan] == ['setup_upstream.py', 'run_all.py', 'run_gdn.py', 'run_kv_heads.py', 'run_kv_heads.py', 'run_mla.py', 'run_mla.py']
    for _, cmd in plan[1:]:
        assert value(cmd, '--batch-size') == '8'
        assert value(cmd, '--label') == 'a100'
    assert value(plan[1][1], '--tasks') == 'mqar,kv_overwrite'
    assert '--no-state-sweep' in plan[1][1]
    assert value(plan[2][1], '--seeds') == '101,137'
    assert [value(cmd, '--seed') for _, cmd in plan[3:]] == ['101','137','101','137']


def test_dry_run_does_not_execute(monkeypatch, capsys):
    def fail(*args, **kwargs):
        pytest.fail('Dry run вызвал subprocess')
    monkeypatch.setattr(runner.subprocess, 'run', fail)
    assert runner.main(['--dry-run']) == 0
    assert '63 обучений' in capsys.readouterr().out


def test_failed_stage_stops_pipeline(monkeypatch):
    called = []
    def fake(cmd, cwd, env):
        assert cwd == runner.ROOT
        assert env['PYTHONPATH'].split(os.pathsep)[:2] == [str(runner.ROOT), str(runner.ROOT / 'overnight')]
        called.append(cmd[2])
        return subprocess.CompletedProcess(cmd, 3 if len(called) == 2 else 0)
    monkeypatch.setattr(runner.subprocess, 'run', fake)
    assert runner.main([]) == 3
    assert called == ['setup_upstream.py', 'run_all.py']


@pytest.mark.parametrize('args', [['--batch-size', '0'], ['--seeds', '-1'], ['--seeds', '73,73'], ['--tasks', 'unknown']])
def test_reject_invalid_parameters(args):
    with pytest.raises(SystemExit):
        runner.parse_args(args)


def test_no_arguments_defaults():
    a = runner.parse_args([])
    assert a.batch_size == 16
    assert a.label == 'gpu'
    assert a.seeds == '73,101,137'
    assert a.tasks == 'mqar'
    plan = runner.commands(a)
    assert len(plan) == 9
    for _, cmd in plan[1:]:
        assert value(cmd, '--batch-size') == '16'
        assert value(cmd, '--label') == 'gpu'
    assert value(plan[1][1], '--tasks') == 'mqar'
    assert value(plan[1][1], '--seeds') == a.seeds
    assert value(plan[2][1], '--seeds') == a.seeds
    for script in ('run_kv_heads.py', 'run_mla.py'):
        assert [value(cmd, '--seed') for _, cmd in plan if cmd[2] == script] == ['73','101','137']


def test_all_stages_called_in_order(monkeypatch):
    called = []
    def fake(cmd, cwd, env):
        assert cwd == runner.ROOT
        assert env['PYTHONPATH'].split(os.pathsep)[:2] == [str(runner.ROOT), str(runner.ROOT / 'overnight')]
        called.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(runner.subprocess, 'run', fake)
    assert runner.main([]) == 0
    assert called == [cmd for _,cmd in runner.commands(runner.parse_args([]))]


def test_default_child_protocols():
    from attention_lab.bench import parse_args as lab_parse
    from attention_lab.gdn_experiment import parse as gdn_parse
    from attention_lab.kv_heads import parse as kv_parse
    from attention_lab.mla_experiment import parse as mla_parse
    parsers = {'run_all.py':lab_parse, 'run_gdn.py':gdn_parse,
               'run_kv_heads.py':kv_parse, 'run_mla.py':mla_parse}
    for _,cmd in runner.commands(runner.parse_args([]))[1:]:
        cli = [x for x in cmd[3:] if x != '--skip-tests']
        a = parsers[cmd[2]](cli)
        assert (a.steps,a.warmup,a.reps) == (1200,20,100)
        if cmd[2] == 'run_all.py':
            assert a.batch == 16 and a.tasks == ['mqar'] and len(a.architectures) == 13
            assert a.lengths == [512] and a.batches == [16] and not a.state_sweep
        else:
            assert a.batch_size == 16
            if cmd[2] != 'run_gdn.py':
                assert a.lengths == [1024,2048]
                assert a.train_length == 512


@pytest.mark.parametrize('previous', [None, '/tmp/custom', '/tmp/custom' + os.pathsep + str(runner.ROOT)])
def test_child_environment(monkeypatch, previous):
    if previous is None:
        monkeypatch.delenv('PYTHONPATH', raising=False)
    else:
        monkeypatch.setenv('PYTHONPATH', previous)
    paths = runner.child_environment()['PYTHONPATH'].split(os.pathsep)
    assert paths[:2] == [str(runner.ROOT), str(runner.ROOT / 'overnight')]
    assert len(paths) == len(set(paths))
    if previous:
        assert '/tmp/custom' in paths
    assert os.environ.get('PYTHONPATH') == previous


def test_real_subprocess_from_foreign_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('PYTHONPATH', raising=False)
    code = (
        'from pathlib import Path; import importlib.util, recall_model; '
        f'assert Path.cwd() == Path({str(runner.ROOT)!r}); '
        'assert Path("datasets/mqar-v1.zip").is_file(); '
        'assert importlib.util.find_spec("overnight.dsa") is not None; '
        'assert importlib.util.find_spec("scratch_lm") is not None'
    )
    result = runner.run_command([sys.executable, '-c', code])
    assert result.returncode == 0
    assert not list(tmp_path.iterdir())
