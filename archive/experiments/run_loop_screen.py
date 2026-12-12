import json,subprocess,os
from pathlib import Path
root=Path('runs/tft_loop_screen_v1');root.mkdir(exist_ok=True)
protocol={'widths':[48,96],'seed':42,'scope':'tie layer0 and layer1 LSTM parameters separately within encoder and decoder; not entire TFT recurrent block','repetitions':2,'objective':'MAE','lr':.0003,'max_epochs':100,'min_epochs':25,'patience':12,'baseline':'existing matched MAE nonshared widths48/96','selection':'validation MAE','test_status':'previously inspected exploratory'}
(root/'protocol.json').write_text(json.dumps(protocol,indent=2))
patch='''
import functools
_original_tft_init=TemporalFusionTransformer.__init__
@functools.wraps(_original_tft_init)
def _shared_init(self,*args,**kwargs):
    _original_tft_init(self,*args,**kwargs)
    for block in [self.lstm_encoder,self.lstm_decoder]:
        for name in ['weight_ih','weight_hh','bias_ih','bias_hh']:
            setattr(block,name+'_l1',getattr(block,name+'_l0'))
            assert getattr(block,name+'_l1') is getattr(block,name+'_l0')
    print('SHARED_LSTM_INIT_OK',sum(p.numel() for p in self.parameters()),flush=True)
TemporalFusionTransformer.__init__=_shared_init
'''
source=Path('train_teacher_large_mae.py').read_text();rows=[]
for width in [48,96]:
 out=root/f'width{width}'
 if not (out/'metrics.json').exists():
  s=source.replace('class Student(nn.Module):',patch+'\nclass Student(nn.Module):').replace('hidden_size=96',f'hidden_size={width}').replace('hidden_continuous_size=24',f'hidden_continuous_size={width//4}')
  script=root/f'train_shared{width}.py';script.write_text(s)
  with (root/f'width{width}.log').open('a') as log:
   p=subprocess.run(['teacher-env/bin/python','-u',str(script),'--epochs','100','--out',str(out)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(Path.cwd())})
  if p.returncode:raise RuntimeError(f'width{width} failed')
 m=json.loads((out/'metrics.json').read_text());rows.append({'width':width,'parameters':m['teacher_parameters'],'val_MAE':m['splits']['val']['teacher']['MAE'],'test_MAE':m['splits']['test']['teacher']['MAE'],'leakage_delta':m['decoder_leakage_delta']});(root/'progress.json').write_text(json.dumps(rows,indent=2));print('COMPLETED',rows[-1],flush=True)
(root/'summary.json').write_text(json.dumps({'protocol':protocol,'runs':rows},indent=2))
