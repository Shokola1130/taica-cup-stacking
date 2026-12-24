"""Offline integrity and terminal geometry audit for recorded cup-stacking demonstrations.
Not an independent ACT rollout score. Use before training.
"""
import argparse, json, subprocess
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

def audit(root):
    meta=json.loads((root/'meta/info.json').read_text())
    frames=pq.read_table(sorted((root/'data').rglob('*.parquet'))).to_pandas()
    episodes=pq.read_table(sorted((root/'meta/episodes').rglob('*.parquet'))).to_pandas()
    fps=meta['fps']
    assert len(frames)==meta['total_frames']
    assert len(episodes)==meta['total_episodes']
    assert np.array_equal(frames['index'].to_numpy(),np.arange(len(frames)))
    result=[]
    for i, g in frames.groupby('episode_index',sort=True):
        g=g.sort_values('frame_index')
        assert np.array_equal(g.frame_index.to_numpy(),np.arange(len(g)))
        assert np.max(abs(g.timestamp.to_numpy()-np.arange(len(g))/fps))<1e-4
        em=episodes.loc[episodes.episode_index==i]
        assert len(em)==1 and int(em.iloc[0].length)==len(g)
        b=np.stack(g['object_position.blue_cup'])
        p=np.stack(g['object_position.pink_cup'])
        a=np.stack(g.action)
        s=np.stack(g['observation.state'])
        assert a.shape==(len(g),8) and s.shape==(len(g),9)
        assert all(np.isfinite(x).all() for x in (b,p,a,s))
        assert g.task_index.nunique()==1
        delta=b-p
        good=(np.max(np.abs(delta[:,:2]),axis=1)<=.02)&(delta[:,2]>=.08)&(delta[:,2]<=.10)
        hold=int(fps)
        close=np.flatnonzero(a[:,-1]<0)
        result.append({'episode':int(i),'frames':len(g),'task':int(g.task_index.iloc[0]),'start_cup_offset_m':delta[0].tolist(),'final_cup_offset_m':delta[-1].tolist(),'peak_blue_lift_m':float(np.max(b[:,2]-b[0,2])),'stable_last_second':bool(len(g)>=hold and good[-hold:].all()),'final_gripper_open_command':bool(a[-1,-1]>0),'close_first_frame':int(close[0]) if len(close) else None,'close_last_frame':int(close[-1]) if len(close) else None})
    videos={}
    for directory in (root/'videos').iterdir():
        if not directory.is_dir():continue
        streams=[]
        for p in sorted(directory.rglob('*.mp4')):
            import av
            with av.open(str(p)) as container:
                st=container.streams.video[0]
                rate=st.average_rate
                count=sum(1 for _ in container.decode(st))
            probe={'streams':[{'r_frame_rate':f'{rate.numerator}/{rate.denominator}','nb_frames':str(count)}]}
            streams+=probe['streams']
        assert streams and all(x['r_frame_rate']==f'{fps}/1' for x in streams)
        total=sum(int(x['nb_frames']) for x in streams)
        assert total==len(frames)
        videos[directory.name]=total
    assert set(videos)=={'observation.images.front','observation.images.wrist'}
    valid=sum(x['stable_last_second'] and x['final_gripper_open_command'] and x['peak_blue_lift_m']>=.035 for x in result)
    return {'classification':'scripted demonstration audit, not ACT success rate','episodes':len(result),'frames':len(frames),'fps':fps,'video_frames':videos,'strict_valid':valid,'episode_details':result,'eligible_for_40_demo_training':valid>=40 and valid==len(result)}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--require-minimum',type=int,default=0)
    args=parser.parse_args()
    data=audit(args.dataset)
    print(json.dumps(data,indent=2))
    if data['strict_valid']!=data['episodes'] or data['strict_valid']<args.require_minimum:
        raise SystemExit(1)
