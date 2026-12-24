from pathlib import Path
p=Path('course/scripts/rollout.py')
s=p.read_text()
old='        while simulation_app.is_running():\n            with torch.inference_mode():\n'
assert s.count(old)==1
s=s.replace(old,'        diag_step = 0\n        while simulation_app.is_running():\n            with torch.inference_mode():\n')
old='                actions = policy.get_action(policy_obs_dict).to(env.device)\n'
assert s.count(old)==1
new='''                # Diagnostic-only trace: read observations, never alter action or official termination.
                import csv as _diag_csv
                import os as _diag_os
                from PIL import Image as _DiagImage
                from pathlib import Path as _DiagPath
                _diag_dir = _DiagPath(_diag_os.environ["CUP_DIAGNOSTIC_DIR"])
                _diag_dir.mkdir(parents=True, exist_ok=True)
                if diag_step % 6 == 0:
                    _b = env.scene["blue_cup"].data.root_pos_w.detach().cpu().numpy()
                    _p = env.scene["pink_cup"].data.root_pos_w.detach().cpu().numpy()
                    with (_diag_dir / "trace.csv").open("a", newline="") as _f:
                        _w = _diag_csv.writer(_f)
                        for _e in range(batch):
                            if not bool(done_mask[_e]):
                                _w.writerow([episodes_done + _e, diag_step, *_b[_e], *_p[_e]])
                if diag_step % 60 == 0:
                    for _e in range(batch):
                        if bool(done_mask[_e]):
                            continue
                        for _cam in ("front", "wrist"):
                            if _cam in policy_obs_dict:
                                _arr = policy_obs_dict[_cam][_e].detach().cpu().numpy().astype("uint8")
                                _DiagImage.fromarray(_arr[:, :, :3]).save(_diag_dir / f"ep{episodes_done+_e:03d}_step{diag_step:04d}_{_cam}.jpg", quality=85)
                diag_step += 1
                actions = policy.get_action(policy_obs_dict).to(env.device)
'''
s=s.replace(old,new)
out=p.with_name('rollout_cup_diagnostic.py')
out.write_text(s)
compile(s,str(out),'exec')
print(out)
