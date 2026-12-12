from pathlib import Path
exec(Path('runs/chrono_residual_v1/train_chrono_tft.py').read_text().split('class Student(nn.Module):')[0])
r=Path('runs/chrono_residual_v1');cache=r/'cache';cache.mkdir(exist_ok=True)
torch.set_num_threads(4)
xs,ys,frames,meta=prepare(cache)
ds=torch.load(r/'predictor/dataset.pkl',map_location='cpu',weights_only=False)
p=next((r/'predictor/checkpoints').glob('teacher-best*.ckpt'));model=TemporalFusionTransformer.load_from_checkpoint(str(p)).cuda().eval()
import shutil
shutil.copy2(r/'predictor/test_teacher_targets.npz',cache/'train_teacher_targets.npz')
for split in ['val','test']:
 dataset=TimeSeriesDataSet.from_dataset(ds,frames[split],stop_randomization=True);ids=[];preds=[];features=[]
 hook=model.output_layer.register_forward_pre_hook(lambda m,args:features.append(args[0].detach().cpu().numpy()))
 with torch.no_grad():
  for x,_ in dataset.to_dataloader(train=False,batch_size=128,num_workers=0):
   ids.extend(dataset.x_to_index(x)['series'].astype(int).tolist());x={k:v.cuda() if torch.is_tensor(v) else v for k,v in x.items()};preds.append(model(x).prediction.cpu().numpy())
 hook.remove();order=np.argsort(ids);assert np.array_equal(np.sort(ids),np.arange(len(ys[split])))
 np.savez_compressed(cache/(split+'_teacher_targets.npz'),x=xs[split],truth=ys[split],teacher_quantiles=np.concatenate(preds)[order].clip(0),teacher_hidden=np.concatenate(features)[order],quantile_levels=np.array([.5]))
s=Path('loop_diffusion_paired.py').read_text().replace('runs/loop_diffusion_paired42','runs/chrono_residual_v1/diffusion').replace('runs/tft_width56_shared/width56/','runs/chrono_residual_v1/cache/')
s=s.replace('in-sample paired residuals; chronological out-of-fold residuals NOT yet constructed','chronological held-out residuals: predictor trained before June2014, selected June-Aug2014; diffusion trained Sept2014-Feb2015; selected original2015 validation')
Path('chrono_diffusion.py').write_text(s)
print('CHRONO_CACHE_READY',flush=True)
