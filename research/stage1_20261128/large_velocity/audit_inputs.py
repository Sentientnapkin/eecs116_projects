#!/usr/bin/env python3
"""Freeze model provenance and first physical K=5 input window evidence."""
import csv,hashlib,json,zipfile
from pathlib import Path
F=Path(__file__).resolve().parent
G=Path('/data/backups/rganapa/Sebastian/gen3')
ep='s3v3va-fo-9300457'; zpath=G/'out/keep'/f'{ep}.zip'
base=f'{ep}/mav0/cam0/'
def sha(b): return hashlib.sha256(b).hexdigest()
with zipfile.ZipFile(zpath) as z:
    meta=json.loads(z.read(f'{ep}/episode.json'))
    cameras=list(csv.reader(line.decode().strip() for line in z.read(base+'data.csv').splitlines() if line and not line.startswith(b'#')))
    six=cameras[:6]
    frames=[]
    for i,row in enumerate(six):
        t=int(row[0]); name=base+'data/'+row[1]
        frames.append({'index':i,'timestamp_ns':t,'timestamp_s':t/1e9,'archive_path':name,'png_sha256':sha(z.read(name))})
    imu=list(csv.reader(line.decode().strip() for line in z.read(f'{ep}/mav0/imu0/data.csv').splitlines() if line and not line.startswith(b'#')))
    imu_times=[int(row[0]) for row in imu]
    trace=next((F/'evals/pilot_A160ft_period1/pilot_A160ft_period1-cd25b606'/ep/'report/logs').glob('*/stderr.txt')).read_text()
    events=[line for line in trace.splitlines() if 'event=' in line]
    first=[line for line in events if 'id=1 ' in line]
    out={'episode_id':ep,'archive':str(zpath),'archive_sha256':sha(zpath.read_bytes()),
         'original_camera_resolution':meta['config']['image'],'camera_rate_hz':meta['config']['episode']['frame_rate_hz'],
         'evaluator_input_resolution':'320x240 RGB (the pinned host frame_width/frame_height)',
         'first_window':{'source_index':0,'endpoint_index':5,'K':5,'source_timestamp_s':frames[0]['timestamp_s'],
                         'endpoint_timestamp_s':frames[5]['timestamp_s'],'frames':frames,
                         'trace_launch':first[0],'trace_complete':first[1],
                         'imu_sample_span_s':[min(t for t in imu_times if frames[0]['timestamp_ns']<=t<=frames[5]['timestamp_ns'])/1e9,
                                               max(t for t in imu_times if frames[0]['timestamp_ns']<=t<=frames[5]['timestamp_ns'])/1e9]},
         'calibration':{'T_imu_cam_camera_to_imu_body':meta['config']['imu']['T_imu_cam'],
                        'T_cam_imu_inverse':meta['config']['imu']['T_cam_imu'],
                        'camera':meta['config']['camera']},
         'model':{'run':str(G/'agents/netv2/runs/A160ft'),'checkpoint_sha256':sha((G/'agents/netv2/runs/A160ft/best.pt').read_bytes()),
                  'generated_source':str(G/'agents/netv2/src/A160ft.c'),'generated_source_sha256':sha((G/'agents/netv2/src/A160ft.c').read_bytes())},
         'inference_integrity':'endpoint only; trace confirms pair 0→5 and completion equals endpoint target timestamp; ground truth is not available to C predictor'}
    p=F/'input_audit.json';q=p.with_suffix('.json.tmp');q.write_text(json.dumps(out,indent=2)+'\n');q.replace(p)
    print(p)
