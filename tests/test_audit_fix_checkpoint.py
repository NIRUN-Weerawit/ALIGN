"""Staged checkpoints left unmirrored by an interrupted process reach the output on resume."""
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
import torch

import training.checkpoint_io as checkpoint_io
from training.checkpoint_io import CheckpointWriter

ROOT = Path(__file__).resolve().parents[1]


def payload(epoch):
    return dict(epoch=epoch,model_state_dict={'weight':torch.full((16,),float(epoch))})


def epoch_of(path):
    return torch.load(path,weights_only=True)['epoch']


def interrupted_writer(output,staging,*filenames,epoch=2):
    """Local saves succeed but their mirrors never land, as after a kill mid-mirror."""
    writer=CheckpointWriter(output,staging)
    writer._copy_atomic=lambda source,destination:None
    with writer:
        for filename in filenames:writer.save(filename,payload(epoch))
    return writer


def test_killed_process_checkpoints_are_mirrored_by_next_writer(tmp_path):
    output,staging=tmp_path/'output',tmp_path/'stage'
    script=textwrap.dedent(f'''
        import os,time,torch
        from training.checkpoint_io import CheckpointWriter
        writer=CheckpointWriter({str(output)!r},{str(staging)!r})
        writer._copy_atomic=lambda source,destination:time.sleep(1000)
        with writer:
            for name in ['intention_best.pt','training_last.pt','epoch_001.pt']:
                writer.save(name,dict(epoch=1,weight=torch.ones(4)))
            os._exit(0)
    ''')
    subprocess.run([sys.executable,'-c',script],cwd=ROOT,check=True,timeout=120)
    assert not output.exists() or not list(output.glob('*.pt'))
    with CheckpointWriter(output,staging) as writer:pass  # runner SKIP-branch flush
    for name in ['intention_best.pt','training_last.pt','epoch_001.pt']:
        assert epoch_of(output/name)==1
    assert not [p for p in writer.local.iterdir() if p.suffix in ('.ready','.resync','.tmp','.link')]


def test_same_size_stale_output_with_newer_mtime_is_replaced(tmp_path):
    # Legacy mirrors were stamped with copy time, which can postdate a newer
    # local save when the older copy was still in flight (coalescing race).
    output,staging=tmp_path/'output',tmp_path/'stage'
    output.mkdir()
    names=['intention_best.pt','training_last.pt']
    writer=interrupted_writer(output,staging,*names,epoch=1)
    for name in names:(output/name).write_bytes((writer.local/name).read_bytes())
    interrupted_writer(output,staging,*names,epoch=2)
    for name in names:
        local=(writer.local/name).stat()
        os.utime(output/name,ns=(local.st_atime_ns,local.st_mtime_ns+10**9))
        remote=(output/name).stat()
        assert epoch_of(output/name)==1
        assert local.st_size==remote.st_size and remote.st_mtime_ns>=local.st_mtime_ns
    with CheckpointWriter(output,staging):pass
    assert epoch_of(output/'intention_best.pt')==epoch_of(output/'training_last.pt')==2


def test_matching_output_is_not_recopied_and_mtime_is_carried(tmp_path):
    output,staging=tmp_path/'output',tmp_path/'stage'
    with CheckpointWriter(output,staging) as writer:
        writer.save('training_last.pt',payload(3));writer.save('epoch_003.pt',payload(3))
    for name in ['training_last.pt','epoch_003.pt']:
        assert (output/name).stat().st_mtime_ns==(writer.local/name).stat().st_mtime_ns
    second=CheckpointWriter(output,staging)
    copies=[]
    second._copy_atomic=lambda source,destination:copies.append(destination.name)
    with second:pass
    assert copies==[]
    assert not [p for p in second.local.iterdir() if p.name.endswith('.resync')]


def test_resync_mirror_failure_surfaces_on_normal_exit(tmp_path):
    output,staging=tmp_path/'output',tmp_path/'stage'
    interrupted_writer(output,staging,'training_last.pt')
    writer=CheckpointWriter(output,staging)
    def fail(*args):raise OSError('still offline')
    writer._copy_atomic=fail
    with pytest.raises(RuntimeError,match='local files retained'):
        with writer:pass
    assert epoch_of(writer.local/'training_last.pt')==2


def test_new_save_supersedes_queued_resync_and_resync_does_not_apply_backpressure(tmp_path):
    output,staging=tmp_path/'output',tmp_path/'stage'
    names=['intention_best.pt','training_last.pt',*[f'epoch_{i:03d}.pt' for i in range(1,6)]]
    interrupted_writer(output,staging,*names,epoch=2)
    writer=CheckpointWriter(output,staging)
    started,release=threading.Event(),threading.Event()
    copied=[]
    original=writer._copy_atomic
    def slow(source,destination):
        copied.append((destination.name,epoch_of(source)))
        if destination.name=='intention_best.pt':
            started.set();assert release.wait(10)
        original(source,destination)
    writer._copy_atomic=slow
    try:
        with writer:
            assert started.wait(10)
            assert writer.status()['pending_files']==len(names)-1
            done=threading.Event()
            def save():
                writer.save('training_last.pt',payload(3))
                writer.save('epoch_006.pt',payload(3))  # new name, must not wait
                done.set()
            threading.Thread(target=save,daemon=True).start()
            assert done.wait(10)
            release.set()
    finally:release.set()
    assert [name for name,_ in copied].count('training_last.pt')==1
    assert ('training_last.pt',3) in copied
    assert epoch_of(output/'training_last.pt')==epoch_of(output/'epoch_006.pt')==3
    for name in names[2:]:assert epoch_of(output/name)==2
    assert not [p for p in writer.local.iterdir() if p.suffix in ('.ready','.resync')]


@pytest.mark.parametrize('staged',[False,True])
def test_temporary_is_fsynced_before_publication(tmp_path,monkeypatch,staged):
    output=tmp_path/'output'
    writer=CheckpointWriter(output,tmp_path/'stage' if staged else None)
    directory=writer.local if staged else output
    calls=[]
    real=checkpoint_io._fsync_path
    def record(path,best_effort=False):
        path=Path(path)
        calls.append((path.suffix if path.is_file() else 'dir',best_effort,(directory/'training_last.pt').exists()))
        real(path,best_effort)
    monkeypatch.setattr(checkpoint_io,'_fsync_path',record)
    with writer:writer.save('training_last.pt',payload(1))
    assert calls==[('.tmp',False,False),('dir',True,True)]
    assert epoch_of(output/'training_last.pt')==1


def test_fsync_helper_is_best_effort_only_when_requested(tmp_path):
    checkpoint_io._fsync_path(tmp_path,best_effort=True)
    checkpoint_io._fsync_path(tmp_path/'missing',best_effort=True)
    with pytest.raises(OSError):checkpoint_io._fsync_path(tmp_path/'missing')


def test_resync_never_regresses_newer_output_from_unstaged_resume(tmp_path):
    output,staging=tmp_path/'output',tmp_path/'stage'
    with CheckpointWriter(output,staging) as writer:  # staged run, epochs 1-5
        for epoch in range(1,6):
            writer.save('intention_best.pt',payload(epoch));writer.save('training_last.pt',payload(epoch))
    with CheckpointWriter(output) as writer:  # resumed without staging, epochs 6-8
        for epoch in range(6,9):
            writer.save('intention_best.pt',payload(epoch));writer.save('training_last.pt',payload(epoch))
    writer=CheckpointWriter(output,staging)
    assert epoch_of(writer.resume_path())==8
    with writer:pass  # staged again; SKIP-branch flush or killed before any save
    assert epoch_of(output/'training_last.pt')==epoch_of(output/'intention_best.pt')==8
    assert epoch_of(CheckpointWriter(output,staging).resume_path())==8
    assert not [p for p in writer.local.iterdir() if p.name.endswith('.resync')]


def test_resync_equal_epoch_prefers_later_write(tmp_path):
    local,remote=tmp_path/'local.pt',tmp_path/'remote.pt'
    torch.save(payload(4),local);torch.save(dict(payload(4),extra=torch.zeros(3)),remote)
    stat=local.stat()
    os.utime(remote,ns=(stat.st_atime_ns,stat.st_mtime_ns+10**9))
    assert not checkpoint_io._resync_needed(local,remote)  # retrained later in output, or legacy mirror
    os.utime(remote,ns=(stat.st_atime_ns,stat.st_mtime_ns-10**9))
    assert checkpoint_io._resync_needed(local,remote)
    remote.write_bytes(b'torn')
    assert checkpoint_io._resync_needed(local,remote)
    assert checkpoint_io._resync_needed(local,tmp_path/'missing.pt')


def test_discard_staged_keeps_old_run_out_of_fresh_output(tmp_path):
    output,staging=tmp_path/'run'/'variant',tmp_path/'stage'
    with CheckpointWriter(output,staging) as writer:
        for name in ['intention_last.pt','intention_best_val_loss.pt','intention_best.pt','epoch_005.pt','training_last.pt']:
            writer.save(name,payload(5))
    import shutil;shutil.rmtree(tmp_path/'run');output.mkdir(parents=True)
    fresh=CheckpointWriter(output,staging)
    fresh.discard_staged()
    with fresh:
        with pytest.raises(RuntimeError,match='precede'):fresh.discard_staged()
        fresh.save('training_last.pt',payload(1))
    assert sorted(p.name for p in output.iterdir())==['training_last.pt']
    assert epoch_of(output/'training_last.pt')==1
    assert sorted(p.name for p in fresh.local.iterdir() if not p.name.startswith('.'))==['training_last.pt']


def test_runner_order_saves_do_not_wait_for_resync_backlog(tmp_path):
    output,staging=tmp_path/'output',tmp_path/'stage'
    archives=[f'epoch_{i:03d}.pt' for i in range(1,21)]
    interrupted_writer(output,staging,'intention_best.pt',*archives,'training_last.pt',epoch=20)
    writer=CheckpointWriter(output,staging)
    original,copied=writer._copy_atomic,[]
    def slow(source,destination):
        time.sleep(0.05);original(source,destination);copied.append(destination.name)
    writer._copy_atomic=slow
    backlog_done=[]
    with writer:
        for epoch in (21,22,23):  # runner order: best, archive, latest
            for name in ['intention_best.pt',f'epoch_{epoch:03d}.pt','training_last.pt']:
                writer.save(name,payload(epoch))
                backlog_done.append(sum(name in archives for name in copied))
    assert max(backlog_done)<=2, backlog_done  # FIFO would wait for ~20 archive copies
    for name in archives:assert epoch_of(output/name)==20
    for name in ['intention_best.pt','training_last.pt','epoch_023.pt']:assert epoch_of(output/name)==23
