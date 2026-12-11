"""Configured two or four physical GPUs, addressed by UUID; never terminate other jobs."""
import csv
import os
import subprocess
import threading
import time
import torch


def gpu_inventory():
    def query(args):
        p = subprocess.run(['nvidia-smi', *args, '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, check=True, timeout=15)
        return list(csv.reader(p.stdout.splitlines()))
    gpus = [{k:v.strip() for k,v in zip(('index','uuid','name','memory_total_mib','memory_used_mib','utilization_percent'), row)}
            for row in query(['--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu'])]
    apps = [{k:v.strip() for k,v in zip(('uuid','pid','memory_mib','process'),row)}
            for row in query(['--query-compute-apps=gpu_uuid,pid,used_memory,process_name'])]
    return {'gpus':gpus,'compute_processes':apps}


def require_idle(uuids, *, expected_ranks=4):
    if (type(expected_ranks) is not int or expected_ranks not in (2,4)
        or len(uuids) != expected_ranks or len(set(uuids)) != expected_ranks):
        raise ValueError('Exactly the configured two or four distinct physical GPU UUIDs required')
    data = gpu_inventory()
    by_uuid = {g['uuid']:g for g in data['gpus']}
    if not set(uuids) <= set(by_uuid):
        raise ValueError('configured physical GPU UUID absent')
    busy = [p for p in data['compute_processes'] if p['uuid'] in uuids]
    # Also reject graphics/non-compute contention reported by board telemetry.
    busy_boards = [by_uuid[u] for u in uuids if float(by_uuid[u]['utilization_percent']) > 5
                   or float(by_uuid[u]['memory_used_mib']) > 1024]
    if busy or busy_boards:
        raise RuntimeError('Target GPUs busy; waiting, no process was signalled: ' + str(busy or busy_boards))
    return data


def configure_torch():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


def environment():
    return {'torch':str(torch.__version__), 'cuda':torch.version.cuda,
            'cudnn':torch.backends.cudnn.version(), 'tensor_dtype':'float32',
            'tf32_cudnn':torch.backends.cudnn.allow_tf32,
            'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,
            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'gpus':gpu_inventory()['gpus'] if torch.cuda.is_available() else []}


class ContentionMonitor:
    """Observed contention is disqualifying; sampling cannot prove perfect exclusivity."""
    def __init__(self, uuid):
        self.uuid=uuid;self.samples=[];self.errors=[];self.stop_event=threading.Event()
    def snapshot(self):
        try:
            rows=[p for p in gpu_inventory()['compute_processes'] if p['uuid']==self.uuid and int(p['pid'])!=os.getpid()]
            self.samples.append({'time_unix':time.time(),'foreign':rows})
        except Exception as error:
            self.errors.append(str(error))
    def start(self):
        self.snapshot()
        def worker():
            while not self.stop_event.wait(1):
                self.snapshot()
        self.thread=threading.Thread(target=worker,daemon=True);self.thread.start();return self
    def stop(self):
        self.stop_event.set();self.thread.join(timeout=20);self.snapshot()
        return {'samples':self.samples,'errors':self.errors,
                'valid':not self.thread.is_alive() and not self.errors and not any(s['foreign'] for s in self.samples),
                'limitation':'process snapshots sampled at approximately1s; very short contention may be missed'}


def bounded_child(command, timeout=600):
    """Use the same owned-PID supervisor for probe roots and elastic workers."""
    from pathlib import Path
    import uuid
    target=None
    for index,arg in enumerate(command):
        if arg=='--output' and index+1<len(command):target=Path(command[index+1]);break
        if isinstance(arg,str) and arg.startswith('--output='):target=Path(arg.split('=',1)[1]);break
    folder=(target.parent/(target.stem+'_supervision')) if target is not None else (Path.cwd()/'diagnostics'/('probe_'+uuid.uuid4().hex))
    folder.mkdir(parents=True,exist_ok=False)
    receipt=supervise_training(command,folder.parent,folder,timeout,grace_seconds=45)
    if receipt.get('cleanup_complete') is not True:
        raise RuntimeError('probe workers remain alive; inspect '+str(folder/'TRAINING_SUPERVISOR.json'))
    if receipt['outcome']=='completed':return
    if receipt['outcome']=='wall_time_limit':raise subprocess.TimeoutExpired(command,timeout)
    if receipt['outcome']=='human_paused':raise RuntimeError('calibration explicitly paused; no further probe launched')
    raise subprocess.CalledProcessError(receipt.get('returncode') or 1,command)


def _read_process(pid):
    """Linux process identity; startticks prevents signalling a reused PID."""
    from pathlib import Path
    try:
        path = Path('/proc') / str(pid)
        raw = (path / 'stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        return {'pid':int(pid),'state':fields[0],'ppid':int(fields[1]),
                'pgrp':int(fields[2]),'session':int(fields[3]),'startticks':fields[19],
                'uid':path.stat().st_uid}
    except (FileNotFoundError,ProcessLookupError,PermissionError,ValueError,IndexError):
        return None


def _same_process(expected, current):
    return bool(current and current['pid']==expected['pid'] and
                current['startticks']==expected['startticks'] and current['uid']==expected['uid'])


def _collect_owned(root_identity, known):
    """Track only descendants of identities previously observed in this launch."""
    from pathlib import Path
    current = {}
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            item = _read_process(int(path.name))
            if item and item['uid']==root_identity['uid']:
                current[item['pid']] = item
    changed = True
    while changed:
        changed = False
        for item in current.values():
            if item['pid'] in known:
                continue
            parent = known.get(item['ppid'])
            if parent and _same_process(parent,current.get(item['ppid'])):
                known[item['pid']] = item.copy();changed=True
    return [item for pid,expected in known.items()
            if _same_process(expected,(item:=current.get(pid))) and item['state']!='Z']


def _signal_owned(identity, signum):
    current = _read_process(identity['pid'])
    if not _same_process(identity,current) or current['state']=='Z':
        return False
    try:
        os.kill(identity['pid'],signum)
        return True
    except ProcessLookupError:
        return False


def _emergency_cleanup(identity, known, grace_seconds):
    """Best-effort bounded cleanup even if receipt storage itself fails."""
    import signal
    deadline=time.monotonic()+grace_seconds;term=set();killed=False
    while True:
        alive=_collect_owned(identity,known)
        if not alive:return True
        for item in alive:
            key=(item['pid'],item['startticks'])
            if key not in term:
                _signal_owned(item,signal.SIGTERM);term.add(key)
        if time.monotonic()>=deadline-1 and not killed:
            for item in alive:_signal_owned(item,signal.SIGKILL)
            killed=True
        if time.monotonic()>=deadline:return not _collect_owned(identity,known)
        time.sleep(.25)


_SUPERVISOR_LINUX = os.name=='posix'


def supervise_training(command, run_dir, round_dir, max_seconds, grace_seconds=45):
    """Bound this launch, including blocked NCCL/I/O, without signalling other jobs.

    Elastic workers create separate sessions, so process-group termination alone
    is insufficient. Every signalled PID must match an actually observed child
    identity (PID, startticks, uid). A live unverified/reused PID is never killed.
    """
    from pathlib import Path
    import signal
    from .common import write,utc
    if not _SUPERVISOR_LINUX:
        raise RuntimeError('formal configured-rank training supervisor requires Linux')
    if not 0 < float(max_seconds) or not 1 <= grace_seconds <= 45:
        raise ValueError('positive timeout and bounded1..45s cleanup required')
    root,output=Path(run_dir),Path(round_dir)
    receipt={'schema':'qrisp.owned-training-supervisor.v1','utc':utc(),'command':list(command),
             'max_seconds':max_seconds,'grace_seconds':grace_seconds,'phase':'starting','events':[]}
    write(output/'TRAINING_SUPERVISOR.json',receipt,exclusive=True)
    started=time.monotonic();known={}
    with (output/'training.stdout').open('xb') as out,(output/'training.stderr').open('xb') as err:
        try:
            proc=subprocess.Popen(command,stdout=out,stderr=err,start_new_session=True)
        except OSError as error:
            receipt.update(phase='terminal',outcome='initialization_failed',returncode=None,
                           cleanup_complete=True,root_identity=None,owned_identities=[],
                           error_type=type(error).__name__,error=str(error))
            write(output/'TRAINING_SUPERVISOR.json',receipt);return receipt
        identity=_read_process(proc.pid)
        if identity is None:
            # A very short child may exit before /proc is read; it is never retried.
            code=proc.wait(timeout=1)
            receipt.update(outcome='completed' if code==0 else 'process_failed',returncode=code,
                           cleanup_complete=True,phase='terminal',root_identity=None,owned_identities=[])
            write(output/'TRAINING_SUPERVISOR.json',receipt);return receipt
        known[proc.pid]=identity.copy();receipt['root_identity']=identity
        reason=None;stop_started=None;term_sent=False;kill_sent=False
        try:
            while True:
                alive=_collect_owned(identity,known)
                code=proc.poll();elapsed=time.monotonic()-started
                if reason is None:
                    if (root/'PAUSED.json').exists():
                        reason='human_paused'
                    elif elapsed>=max_seconds:
                        reason='wall_time_limit'
                    elif code is not None:
                        if not alive:
                            receipt.update(outcome='completed' if code==0 else 'process_failed',
                                           returncode=code,cleanup_complete=True);break
                        reason='process_failed'
                    if reason is not None:
                        stop_started=time.monotonic()
                        receipt['events'].append({'event':'stop_requested','reason':reason,'utc':utc()})
                        if reason in ('wall_time_limit','human_paused'):
                            request={'reason':reason,'utc':utc(),'source':'outer_training_supervisor',
                                     'supervisor_pid':os.getpid()}
                            if not (output/'STOP_REQUEST.json').exists():
                                write(output/'STOP_REQUEST.json',request,exclusive=True)
                else:
                    stop_elapsed=time.monotonic()-stop_started
                    if not alive and code is not None:
                        receipt.update(outcome=reason,returncode=code,cleanup_complete=True);break
                    if stop_elapsed>=min(5,grace_seconds-1) and not term_sent:
                        signalled=[p['pid'] for p in alive if _signal_owned(p,signal.SIGTERM)]
                        receipt['events'].append({'event':'owned_sigterm','pids':signalled,'utc':utc()});term_sent=True
                    if stop_elapsed>=grace_seconds-1 and not kill_sent:
                        signalled=[p['pid'] for p in alive if _signal_owned(p,signal.SIGKILL)]
                        receipt['events'].append({'event':'owned_sigkill','pids':signalled,'utc':utc()});kill_sent=True
                    if stop_elapsed>=grace_seconds:
                        receipt.update(outcome=reason,returncode=proc.poll(),cleanup_complete=not _collect_owned(identity,known));break
                receipt.update(phase='stopping' if reason else 'running',elapsed_seconds=elapsed,
                               owned_identities=list(known.values()),live_owned=alive)
                write(output/'TRAINING_SUPERVISOR.json',receipt)
                time.sleep(.25 if elapsed<5 or reason else 1)
        except BaseException as error:
            clean=_emergency_cleanup(identity,known,grace_seconds)
            receipt.update(phase='terminal',outcome='supervisor_error',error_type=type(error).__name__,
                           error=str(error),returncode=proc.poll(),cleanup_complete=clean,
                           owned_identities=list(known.values()))
            try:write(output/'TRAINING_SUPERVISOR.json',receipt)
            except Exception:pass
            raise
    receipt.update(phase='terminal',utc_finished=utc(),elapsed_seconds=time.monotonic()-started,
                   owned_identities=list(known.values()),live_owned=_collect_owned(identity,known))
    write(output/'TRAINING_SUPERVISOR.json',receipt)
    return receipt
