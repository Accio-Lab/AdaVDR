"""Run-scoped, process-isolated Qwen video decoding shared by both consumers."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from dataclasses import dataclass
from urllib.parse import unquote, urlparse

class VideoDecodeError(RuntimeError):
    pass

@dataclass(frozen=True)
class VideoPath:
    path: str

def local_path(value):
    if not isinstance(value, str):
        raise VideoDecodeError('Only local video paths are supported by this run')
    if value.startswith('file://'):
        value = unquote(urlparse(value).path)
    if not Path(value).is_file():
        raise VideoDecodeError(f'Video file is missing: {value}')
    return str(Path(value).resolve())

@contextlib.contextmanager
def lock_one(paths, deadline):
    handles = [open(p, 'a') for p in paths]
    acquired = None
    try:
        while acquired is None:
            for handle in handles:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = handle
                    break
                except BlockingIOError:
                    continue
            if acquired is None:
                if time.monotonic() >= deadline:
                    raise VideoDecodeError('Video decode/cache lock deadline exceeded')
                time.sleep(0.05)
        yield
    finally:
        if acquired is not None:
            fcntl.flock(acquired, fcntl.LOCK_UN)
        for handle in handles:
            handle.close()

def canonical(ele, image_patch_size):
    path = local_path(ele['video'])
    stat = Path(path).stat()
    fields = ('fps','nframes','min_frames','max_frames','min_pixels','max_pixels',
              'total_pixels','resized_height','resized_width','video_start','video_end')
    config = {k:ele[k] for k in fields if k in ele}
    if 'fps' in config:
        config['fps'] = float(config['fps'])
    return {'version':1, 'video':path, 'size':stat.st_size, 'mtime_ns':stat.st_mtime_ns,
            'image_patch_size':image_patch_size, 'config':config}

def fetch_cached(ele, image_patch_size=14, return_video_sample_fps=False, return_video_metadata=False):
    import torch
    request = canonical(ele, image_patch_size)
    key = hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    root = Path(os.environ.get('VIDEO_DECODE_CACHE_DIR', '/tmp/adavdr_video_decode'))
    root.mkdir(parents=True,exist_ok=True)
    target = root/(key+'.pt')
    failure = root/(key+'.error.json')
    deadline = time.monotonic() + float(os.environ.get('VIDEO_DECODE_TIMEOUT','180'))
    if not target.exists():
        with lock_one([root/(key+'.lock')],deadline):
            if failure.exists():
                saved=json.loads(failure.read_text())
                if time.time()-saved['time'] < 600:
                    raise VideoDecodeError(saved['error'])
            if not target.exists():
                slots=int(os.environ.get('VIDEO_DECODE_CONCURRENCY','4'))
                with lock_one([root/f'slot_{i}.lock' for i in range(slots)],deadline):
                    request_file=root/(key+'.request.json')
                    request_file.write_text(json.dumps(request))
                    tmp=root/(key+f'.{os.getpid()}.tmp')
                    log=root/(key+'.log')
                    error=None
                    try:
                        with log.open('w') as stream:
                            result=subprocess.run([sys.executable,__file__,'--worker',str(request_file),str(tmp)],
                                stdout=stream,stderr=subprocess.STDOUT,
                                timeout=max(0.1,deadline-time.monotonic()),
                                env=dict(os.environ,SAFE_VIDEO_WORKER='1',TORCHCODEC_NUM_THREADS='1',
                                    FORCE_QWENVL_VIDEO_READER='torchcodec',OMP_NUM_THREADS='1',
                                    MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''))
                        if result.returncode != 0:
                            error=f"VideoDecodeError: {request['video']}: " + log.read_text(errors='replace')[-2000:]
                        else:
                            tmp.replace(target)
                    except subprocess.TimeoutExpired:
                        error=f"VideoDecodeError: timeout decoding {request['video']}"
                    finally:
                        tmp.unlink(missing_ok=True)
                    if error:
                        failure.write_text(json.dumps({'time':time.time(),'error':error}))
                        raise VideoDecodeError(error)
    value=torch.load(target,map_location='cpu',weights_only=True,mmap=True)
    video=value['video']; metadata=value['metadata']
    final=(video,metadata) if return_video_metadata else video
    return (final,value['sample_fps']) if return_video_sample_fps else final

def worker(request_file,output):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from qwen_vl_utils.vision_process import fetch_video
    request=json.loads(Path(request_file).read_text())
    (video,metadata),fps=fetch_video({'video':request['video'],**request['config']},
        image_patch_size=request['image_patch_size'],return_video_sample_fps=True,return_video_metadata=True)
    metadata['duration']=metadata['total_num_frames']/metadata['fps']
    torch.save({'video':video.contiguous(),'metadata':metadata,'sample_fps':fps},output)

if __name__=='__main__':
    assert sys.argv[1]=='--worker'
    worker(sys.argv[2],sys.argv[3])
