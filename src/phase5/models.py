"""The five locked Phase5 Keras models. No training or device setup at import."""
from pathlib import Path
import csv
import math

SPECS={
 'A_RR':(('raw','raw'),(28,56,112,112),(256,128),221370),
 'A_FF':(('fft','fft'),(28,56,112,112),(256,128),221370),
 'A_RF':(('raw','fft'),(28,56,112,112),(256,128),221370),
 'B102_FF':(('fft','fft'),(21,42,84,82),(128,64),102094),
 'B220_F':(('fft',),(48,96,192,200),(128,),221426),
}
LABELS=('Ball_007','Ball_014','Ball_021','IR_007','IR_014','IR_021','Normal','OR_007','OR_014','OR_021')
HERE=Path(__file__).resolve().parent


def build(keras,name):
    modes, widths, head, _=SPECS[name]
    ll=keras.layers
    inputs, branches=[],[]
    for i,mode in enumerate(modes,1):
        p=f'b{i}_{mode}'
        tensor=ll.Input((1024 if mode=='raw' else 513,1),name=p,dtype='float32')
        inputs.append(tensor)
        x=tensor
        for j,(size,k) in enumerate(zip(widths,(7,5,3,3),strict=True),1):
            x=ll.Conv1D(size,k,strides=1,padding='same',activation='relu',name=f'{p}_conv{j}')(x)
            if j<=3:
                x=ll.MaxPooling1D(2,strides=2,padding='valid',name=f'{p}_pool{j}')(x)
        branches.append(ll.GlobalAveragePooling1D(name=f'{p}_gap')(x))
    x=ll.Concatenate(name='fusion_concat')(branches) if len(branches)==2 else branches[0]
    for j,(width,drop) in enumerate(zip(head,(.4,.3)[:len(head)],strict=True),1):
        x=ll.Dense(width,activation='relu',name=f'head_dense{j}')(x)
        x=ll.Dropout(drop,name=f'head_dropout{j}')(x)
    out=ll.Dense(len(LABELS),activation='softmax',name='classifier')(x)
    return keras.Model(inputs=inputs if len(inputs)==2 else inputs[0],outputs=out,name=name)


def inputs_for(protocol,name,x):
    modes=SPECS[name][0]
    unique={m:protocol.preprocess_raw(x) if m=='raw' else protocol.preprocess_fft(x,remove_dc=True)
            for m in dict.fromkeys(modes)}
    items=[unique[m] for m in modes]
    return items if len(items)==2 else items[0]


def audit(keras,model,name):
    modes,widths,head,count=SPECS[name]
    ll=keras.layers
    def need(ok,msg):
        if not ok:
            raise RuntimeError(msg)
    detailed=[]
    def verify(layer,ref,inshape,outshape):
        n_in,c_in=inshape
        n_out,c_out=outshape
        # Post-GAP/head static table represents a vector as length 1.
        shape=lambda n,c:(None,c) if n==1 else (None,n,c)
        out=tuple(layer.output.shape)
        inp=layer.input
        if isinstance(layer,ll.Concatenate):
            need(tuple(i.shape[-1] for i in inp)==(widths[-1],widths[-1]),'Concat input widths')
        elif not isinstance(layer,ll.InputLayer):
            need(tuple(inp.shape)==shape(n_in,c_in),'Layer input shape differs')
        need(out==shape(n_out,c_out) and layer.count_params()==ref,'Layer output/parameter mismatch')
        detailed.append(dict(layer=layer.name,input_shape=shape(n_in,c_in),output_shape=out,parameters=ref))
    branches=[]
    macs=0
    for i,mode in enumerate(modes,1):
        p=f'b{i}_{mode}'
        n=1024 if mode=='raw' else 513
        c=1
        verify(model.get_layer(p),0,(n,c),(n,c))
        weights=[]
        for j,(width,k) in enumerate(zip(widths,(7,5,3,3),strict=True),1):
            conv=model.get_layer(f'{p}_conv{j}')
            cfg=conv.get_config()
            need(isinstance(conv,ll.Conv1D) and cfg['filters']==width and tuple(cfg['kernel_size'])==(k,)
                 and tuple(cfg['strides'])==(1,) and cfg['padding']=='same' and cfg['activation']=='relu'
                 and cfg['use_bias'] and tuple(cfg['dilation_rate'])==(1,) and cfg['groups']==1
                 and cfg['kernel_initializer']['class_name']=='GlorotUniform'
                 and cfg['bias_initializer']['class_name']=='Zeros','Conv contract differs')
            verify(conv,(k*c+1)*width,(n,c),(n,width))
            macs+=n*k*c*width
            weights.extend(id(w) for w in conv.weights)
            c=width
            if j<=3:
                pool=model.get_layer(f'{p}_pool{j}')
                need(isinstance(pool,ll.MaxPooling1D) and tuple(pool.pool_size)==tuple(pool.strides)==(2,)
                     and pool.padding=='valid','Max pool contract differs')
                verify(pool,0,(n,c),(n//2,c))
                n//=2
        gap=model.get_layer(f'{p}_gap')
        need(isinstance(gap,ll.GlobalAveragePooling1D) and not gap.keepdims,'GAP contract differs')
        verify(gap,0,(n,c),(1,c))
        branches.append(set(weights))
    c=widths[-1]*len(modes)
    if len(modes)==2:
        cat=model.get_layer('fusion_concat')
        need(isinstance(cat,ll.Concatenate) and cat.axis==-1 and branches[0].isdisjoint(branches[1]),'Shared weights or concat')
        for i,t in enumerate(cat.input,1):
            need(t is model.get_layer(f'b{i}_{modes[i-1]}_gap').output,'Branch connection order differs')
        verify(cat,0,(1,c),(1,c))
    rates=(.4,.3)[:len(head)]
    for j,(w,drop) in enumerate(zip(head,rates,strict=True),1):
        layer=model.get_layer(f'head_dense{j}')
        cfg=layer.get_config()
        need(isinstance(layer,ll.Dense) and cfg['activation']=='relu' and cfg['units']==w and cfg['use_bias']
             and cfg['kernel_initializer']['class_name']=='GlorotUniform'
             and cfg['bias_initializer']['class_name']=='Zeros','Dense contract differs')
        verify(layer,(c+1)*w,(1,c),(1,w))
        macs+=c*w
        c=w
        layer=model.get_layer(f'head_dropout{j}')
        need(isinstance(layer,ll.Dropout) and layer.rate==drop and layer.seed is None,'Dropout contract differs')
        verify(layer,0,(1,c),(1,c))
    final=model.get_layer('classifier')
    need(final.get_config()['activation']=='softmax' and final.use_bias and final.units==10 and model.output is final.output,
         'Softmax contract differs')
    verify(final,(c+1)*10,(1,c),(1,10))
    macs+=c*10
    trainable=sum(math.prod(w.shape) for w in model.trainable_weights)
    need(trainable==model.count_params()==count and len(detailed)==len(model.layers),'Model count differs')
    with (HERE/'locked/phase5_layers.csv').open(encoding='utf-8-sig',newline='') as stream:
        locked=list(r for r in csv.DictReader(stream) if r['model']==name)
    need(len(locked)==len(detailed) and macs==sum(int(r['macs']) for r in locked),'Locked MAC/layer count differs')
    for row,item in zip(locked,detailed,strict=True):
        expected=lambda length,ch:(None,int(ch)) if length=='1' else (None,int(length),int(ch))
        need(item['input_shape']==expected(row['input_length'],row['in_channels'])
             and item['output_shape']==expected(row['output_length'],row['out_channels'])
             and item['parameters']==int(row['trainable_parameters']),'Locked per-layer shape differs')
    rf,jump=1,1
    for j,k in enumerate((7,5,3,3),1):
        rf+=(k-1)*jump
        if j<=3:
            rf+=jump
            jump*=2
    need(rf==46 and jump==8,'Receptive field differs')
    return dict(trainable=trainable,total=count,macs=macs,local_rf=rf,jump=jump,layers=detailed,
                disjoint_branch_variables=True,class_order=LABELS)

