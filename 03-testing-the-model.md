---
title: "Testing the Model"
teaching: 20 # teaching time in minutes
exercises: 10 # exercise time in minutes
---

:::::::::::::::::::::::::::::::::::::: questions 

- How can I create an APK file that can be installed on an Android device and run the model?

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: objectives

- Learn how to export the model to a format for TinyMaix
- Use the model on a mobile phone

::::::::::::::::::::::::::::::::::::::::::::::::

## Converting the model

Once training is compelete, we need to convert the model
to a form that can be used with [TinyMaix](https://github.com/sipeed/TinyMaix)
on an Android phone.


::::::::::::::::::::::::::::::::::::: challenge 

## Challenge 1: Where can TinyMaix been run?

:::::::::::::::::::::::: solution 

## Output

TinyMaix can run on mobile phones, microcontrollers,
desktop computers and in web browsers

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::


### Converting the model

Convert the model from keras format to tensor flow lite format.

```python
OUTPUT = "models/skin-disease-model.tflite"
model = tf.keras.models.load_model(MODEL_NAME)

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Don't quantize yet.
converter.optimizations = []

tflite_model = converter.convert()

with open(OUTPUT, "wb") as f:
    f.write(tflite_model)

print("Saved:", OUTPUT)
```

```output
Saved artifact at '/tmp/tmp63uq7zpz'. The following endpoints are available:

* Endpoint 'serve'
  args_0 (POSITIONAL_ONLY): TensorSpec(shape=(None, 512, 512, 3), dtype=tf.float32, name='input_layer')
Output Type:
  TensorSpec(shape=(None, 6), dtype=tf.float32, name=None)
Captures:
  134911756201296: TensorSpec(shape=(), dtype=tf.resource, name=None)
  134911756200912: TensorSpec(shape=(), dtype=tf.resource, name=None)
  134911756200336: TensorSpec(shape=(), dtype=tf.resource, name=None)
  134911756201872: TensorSpec(shape=(), dtype=tf.resource, name=None)
  134911756202640: TensorSpec(shape=(), dtype=tf.resource, name=None)
  134911756203792: TensorSpec(shape=(), dtype=tf.resource, name=None)
  134911756203600: TensorSpec(shape=(), dtype=tf.resource, name=None)
  134911756203984: TensorSpec(shape=(), dtype=tf.resource, name=None)
  134911756191888: TensorSpec(shape=(), dtype=tf.resource, name=None)
  134911756204368: TensorSpec(shape=(), dtype=tf.resource, name=None)
Saved: models/skin-disease-model.tflite
```

### Convert the tensorflow lite format model


```python
# Copyright 2022 Sipeed Technology Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import numpy as np
from keras.datasets import mnist
from tensorflow.python.keras.backend import set_session
from tensorflow.python.keras.models import load_model
from tensorflow.keras.models import Model, load_model, Sequential
from tensorflow.keras.layers import Conv2D, Dense, MaxPooling2D, Softmax, Activation, BatchNormalization, Flatten, Dropout, DepthwiseConv2D
from tensorflow.keras.layers import MaxPool2D, AvgPool2D, AveragePooling2D, GlobalAveragePooling2D,ZeroPadding2D,Input,Embedding,PReLU
from keras.callbacks import ModelCheckpoint
from keras.callbacks import TensorBoard
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import keras.backend as K
import tensorflow as tf
import time

#/tensorflow/lite/tools/visualize.py
import re
from tensorflow.lite.python import schema_py_generated as schema_fb

def BuiltinCodeToName(code):
    """Converts a builtin op code enum to a readable name."""
    for name, value in schema_fb.BuiltinOperator.__dict__.items():
        if value == code:
            return name
    return None
def CamelCaseToSnakeCase(camel_case_input):
    """Converts an identifier in CamelCase to snake_case."""
    s1 = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", camel_case_input)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
def FlatbufferToDict(fb, preserve_as_numpy):
    if isinstance(fb, int) or isinstance(fb, float) or isinstance(fb, str):
        return fb
    elif hasattr(fb, "__dict__"):
        result = {}
        for attribute_name in dir(fb):
            attribute = fb.__getattribute__(attribute_name)
            if not callable(attribute) and attribute_name[0] != "_":
                snake_name = CamelCaseToSnakeCase(attribute_name)
                preserve = True if attribute_name == "buffers" else preserve_as_numpy
                result[snake_name] = FlatbufferToDict(attribute, preserve)
        return result
    elif isinstance(fb, np.ndarray):
        return fb if preserve_as_numpy else fb.tolist()
    elif hasattr(fb, "__len__"):
        return [FlatbufferToDict(entry, preserve_as_numpy) for entry in fb]
    else:
        return fb
def CreateDictFromFlatbuffer(buffer_data):
    model_obj = schema_fb.Model.GetRootAsModel(buffer_data, 0)
    model = schema_fb.ModelT.InitFromObj(model_obj)
    return FlatbufferToDict(model, preserve_as_numpy=False)


def read_tflite(tflite_name, log_func=print):
    layers = []
    # Read the model.
    with open(tflite_name, 'rb') as f:
        model_buffer = f.read()

    interpreter = tf.lite.Interpreter(model_content=model_buffer)
    interpreter.allocate_tensors()

    data = CreateDictFromFlatbuffer(model_buffer)
    op_codes = data['operator_codes']
    subg = data['subgraphs'][0]
    tensors = subg['tensors']          #weight, bias here
    input_idxs = subg['inputs']
    output_idxs = subg['outputs']

    # convert name to utf readable
    for i in range(len(tensors)):
        tmp = tensors[i]["name"]
        tmp = bytearray(tmp)
        tensors[i]["name"] = tmp.decode('utf-8')

    # export layer param
    last_pad = None
    for idx in range(len(subg['operators'])):
        layer = subg['operators'][idx]
        l={}
        #layer name
        op_idx = layer['opcode_index']
        op_code = op_codes[op_idx]['builtin_code']
        layer_name = BuiltinCodeToName(op_code)
        l["name"]=layer_name
        l["is_keep"] = 0
        log_func(layer_name)

        #layer param
        layer_param = layer['builtin_options']
        log_func(layer_param)
        if layer_param is not None:
            l.update(layer_param)

        #layer input/output idx
        input_tensor_idx = layer['inputs']
        output_tensor_idx = layer['outputs']

        if len(output_tensor_idx)>1:
            raise Exception("Not support multi output yet")

        if output_tensor_idx[0] in output_idxs:
            l.update({"is_output":1})
            log_func("OUTPUT!")
        else:
            l.update({"is_output":0})

        #input
        input_idx = input_tensor_idx[0]
        if last_pad == None:
            l.update({"in_shape":tensors[input_idx]["shape"]})
        else:
            shape = tensors[input_idx]["shape"]
            shape[1] = shape[1] - last_pad[0] - last_pad[1]
            shape[2] = shape[2] - last_pad[2] - last_pad[3]
            l.update({"in_shape":shape})
        l.update({"in_name":tensors[input_idx]["name"]})
        log_func("    input: %s"%(tensors[input_idx]["name"]))

        if tensors[input_idx]["quantization"]['scale'] is not None:
            l.update({"i_scale":tensors[input_idx]['quantization' ]['scale'][0]})
            l.update({"i_zeropoint":tensors[input_idx]['quantization' ]['zero_point'][0]})
            l.update({"quant":1})
        else:
            l.update({"i_scale":1})
            l.update({"i_zeropoint":0})
            l.update({"quant":0})
        #output
        output_idx = output_tensor_idx[0]
        l.update({"out_shape":tensors[output_idx]["shape"]})
        l.update({"out_name":tensors[output_idx]["name"]})
        log_func("    output: %s"%(tensors[output_idx]["name"]))
        if tensors[output_idx]["quantization"]['scale'] is not None:
            l.update({"o_scale":tensors[output_idx]['quantization' ]['scale'][0]})
            l.update({"o_zeropoint":tensors[output_idx]['quantization' ]['zero_point'][0]})
        else:
            l.update({"o_scale":1})
            l.update({"o_zeropoint":0})

        if layer_name == "CONV_2D" or layer_name == "DEPTHWISE_CONV_2D":
            #filter weight
            weight_idx = input_tensor_idx[1]
            weight = interpreter.get_tensor(weight_idx) #用interpreter获取具体的权重数值
            filters = tensors[weight_idx]['shape'] #卷积核尺寸
            log_func("    filter %d: %s "%(weight_idx, tensors[weight_idx]["name"]))
            #print(weight.shape, filters)
            #print(tensors[weight_idx])
            l.update({"weight":weight})
            if tensors[weight_idx]["quantization"]['scale'] is not None:
                l.update({"w_scale":np.array(tensors[weight_idx]['quantization' ]['scale'])})
                l.update({"w_zeropoint":np.array(tensors[weight_idx]['quantization' ]['zero_point'])})
            else:
                l.update({"w_scale":1})
                l.update({"w_zeropoint":0})
            #filter bias
            bias_idx = input_tensor_idx[2]
            bias = interpreter.get_tensor(bias_idx)
            log_func("    bias %d: %s"%(bias_idx,tensors[bias_idx]["name"]))
            l.update({"bias":bias})
            if tensors[bias_idx]["quantization"]['scale'] is not None:
                l.update({"b_scale":np.array(tensors[bias_idx]['quantization' ]['scale'])})
                l.update({"b_zeropoint":np.array(tensors[bias_idx]['quantization' ]['zero_point'])})
            else:
                l.update({"b_scale":1})
                l.update({"b_zeropoint":0})
            #fuse pad
            if last_pad != None:
                l.update({"padding":2})
                l.update({"pad":last_pad})
        elif layer_name == "MEAN":
            data_idx = input_tensor_idx[1]
            log_func("    data: %s"%(tensors[data_idx]["name"]))
            reduce_idx = interpreter.get_tensor(data_idx)
            l.update({"reduce_idx":reduce_idx-1})
        elif layer_name == "FULLY_CONNECTED":
            weight_idx = input_tensor_idx[1]
            log_func("    weight: %s"%(tensors[weight_idx]["name"]))
            weight = interpreter.get_tensor(weight_idx)
            l.update({"weight":weight})
            if tensors[weight_idx]["quantization"]['scale'] is not None:
                l.update({"w_scale":np.array(tensors[weight_idx]['quantization' ]['scale'])})
                l.update({"w_zeropoint":np.array(tensors[weight_idx]['quantization' ]['zero_point'])})
            else:
                l.update({"w_scale":1})
                l.update({"w_zeropoint":0})
            bias_idx = input_tensor_idx[2]
            if bias_idx >= 0:
                log_func("    bias: %s"%(tensors[bias_idx]["name"]))
                bias = interpreter.get_tensor(bias_idx)
                l.update({"bias":bias})
                if tensors[bias_idx]["quantization"]['scale'] is not None:
                    l.update({"b_scale":np.array(tensors[bias_idx]['quantization' ]['scale'])})
                    l.update({"b_zeropoint":np.array(tensors[bias_idx]['quantization' ]['zero_point'])})
                else:
                    l.update({"b_scale":1})
                    l.update({"b_zeropoint":0})
        elif layer_name == "SOFTMAX":
            log_func("    softmax no param")
        elif layer_name == "RESHAPE":
            log_func("    reshape no param")
        elif layer_name == "PAD":
            log_func("    Dirty deal with PAD")
            layer_next = subg['operators'][idx+1]
            op_idx = layer_next['opcode_index']
            op_code = op_codes[op_idx]['builtin_code']
            layer_next_name = BuiltinCodeToName(op_code)
            if layer_next_name == "CONV_2D" or layer_next_name == "DEPTHWISE_CONV_2D":
                if layer_next['builtin_options']["padding"] == 1:  #valid
                    #print(layer_next)
                    #print(len(input_tensor_idx))
                    pad_idx = input_tensor_idx[1]
                    log_func("    pad: %s"%(tensors[pad_idx]["name"]))
                    pad = interpreter.get_tensor(pad_idx)
                    #print(pad)
                    assert pad[0,0]==0 and pad[0,1]==0 and pad[3,0]==0 and pad[3,1]==0
                    #l.update({"pad":[pad[1][0], pad[1][1], pad[2][0], pad[2][1]]})
                    last_pad = [pad[1][0], pad[1][1], pad[2][0], pad[2][1]]
                    continue
                else:
                    raise Exception("only deal with pad+conv_valid")
            else:
                raise Exception("only deal with pad+conv/dwconv")
        elif layer_name == "ADD":
            if len(input_tensor_idx)>1:
                input_idx1 = input_tensor_idx[1]
                l.update({"in_shape1":tensors[input_idx1]["shape"]})
                l.update({"in_name1":tensors[input_idx1]["name"]})
                log_func("    input1: %s"%(tensors[input_idx1]["name"]))
                if tensors[input_idx]["quantization"]['scale'] is not None:
                    l.update({"i_scale1":tensors[input_idx1]['quantization' ]['scale'][0]})
                    l.update({"i_zeropoint1":tensors[input_idx1]['quantization' ]['zero_point'][0]})
                else:
                    l.update({"i_scale1":1})
                    l.update({"i_zeropoint1":0})
                is_in = 0
                idx0 = -1
                idx1 = -1
                for _i in range(len(layers)):
                    if layers[_i]["out_name"] ==  tensors[input_idx]["name"]:
                        idx0 = _i
                        break
                for _i in range(len(layers)):
                    if layers[_i]["out_name"] ==  tensors[input_idx1]["name"]:
                        idx1 = _i
                        break
                if idx0 < 0 or idx1 < 0:
                    raise Exception("not found input0 or input1 node before!")
                if abs(idx-idx0) > abs(idx-idx1):   #keep far one in tmpbuf
                    layers[idx0]["is_keep"] = 1
                else:
                    layers[idx1]["is_keep"] = 1
            log_func("    add no param")
        elif layer_name in ["SHAPE", "STRIDED_SLICE", "PACK"]:
            log_func("    ignore %s" % layer_name)
            continue
        elif layer_name == "QUANTIZE":
            raise Exception("QUANTIZE not supported, maybe tflite is not quantized model, check your tflite model")
        else:
            raise Exception("Not support layer %s"%layer_name)
        layers.append(l)
        last_pad = None
    return layers
```

```python
# Copyright 2022 Sipeed Technology Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import os,sys
import numpy as np
import tensorflow as tf
import time, struct
from PIL import Image
#try:
#    from .tflite_reader import read_tflite
#except:
#    from tflite_reader import read_tflite


# constant
TM_MDL_INT8  = 0
TM_MDL_INT16 = 1
TM_MDL_FP32  = 2
TM_MDL_FP16  = 3
TM_MDL_FP8_143  = 4
TM_MDL_FP8_152  = 5

TM_FP8_143_BIAS = 9
TM_FP8_152_BIAS = 15


TML_CONV2D    = 0
TML_GAP       = 1
TML_FC        = 2
TML_SOFTMAX   = 3
TML_RESHAPE   = 4
TML_DWCONV2D  = 5

TM_PAD_VALID  = 0
TM_PAD_SAME   = 1

TM_ACT_NONE   = 0
TM_ACT_RELU   = 1

layername2type={\
    "CONV_2D"          :TML_CONV2D,
    "MEAN"             :TML_GAP,
    "FULLY_CONNECTED"  :TML_FC,
    "SOFTMAX"          :TML_SOFTMAX,
    "RESHAPE"          :TML_RESHAPE,
    "DEPTHWISE_CONV_2D":TML_DWCONV2D,
}

MDLBINHEAD_SIZE=64
LAYERHEAD_SIZE= 48

#e is fp16 https://docs.python.org/3/library/struct.html
#fp8 https://arxiv.org/abs/2206.02915
#s.e.m and extra exponents bias

mdl_type = TM_MDL_INT8
unit_sizes= [1,2,4,2,1,1]
unit_size = unit_sizes[mdl_type]
w_types   = ["b","h","f","e","fp8_143","fp8_152"]
w_type    = w_types[mdl_type]
b_types   = ["i","i","f","e","fp8_143","fp8_152"]
b_types_np= [np.int32,np.int32,np.float32,np.float16,np.uint8,np.uint8]
b_type    = b_types[mdl_type]
b_type_np = b_types_np[mdl_type]
bunit_sizes= [4,4,4,2,1,1]
bunit_size = bunit_sizes[mdl_type]


############################### UTILS FUNCTIONS #####################################
def is_mdl_float(mdl_type):
    return ((mdl_type == TM_MDL_FP32) or (mdl_type == TM_MDL_FP16) or (mdl_type == TM_MDL_FP8_143) or (mdl_type == TM_MDL_FP8_152))

def is_mdl_int(mdl_type):
    return ((mdl_type == TM_MDL_INT8) or (mdl_type == TM_MDL_INT16))

def align8(x):
    return (x+7)//8*8

def cal_buf_size(layers, mdl_type, out_deq):
    buf_sizes  = []
    global unit_sizes
    unit_size  = unit_sizes[mdl_type]
    for l in layers:
        if l["is_output"] and out_deq and (mdl_type != TM_MDL_FP32) :  #fp16/fp8 also need deq
            buf_size = align8(np.prod(l["in_shape"])*unit_size)+align8(np.prod(l["out_shape"])*unit_size)+align8(np.prod(l["out_shape"])*4)
        elif (l["name"] == "SOFTMAX"): #reserve float place for deq or  middle
            buf_size = align8(np.prod(l["in_shape"])*unit_size)+align8(np.prod(l["out_shape"])*4)
        else:
            buf_size = align8(np.prod(l["in_shape"])*unit_size)+align8(np.prod(l["out_shape"])*unit_size)

        if (l["name"] == "RESHAPE"):
            buf_size -= align8(np.prod(l["in_shape"])*unit_size) #as reshape is inplace
        #print("%s: %d"%(l["name"], buf_size))
        buf_sizes.append(buf_size)
    buf_size = max(buf_sizes)
    #print(buf_size)
    return buf_size

#dims: 3,h,w,c; 2,1,w,c; 1,1,1,c
def shape2dims(shape):
    dims = [len(shape)] + [1]*(3-len(shape))
    dims.extend(shape)
    return dims

############################### FP8 FUNCTIONS #####################################
# fp32:1.8.23_127, fp16: 1.5.10_15, bf16: 1.8.7_127
# fp8: 1.4.3, 1.5.2
def fp32_to_fp8(fp32, ecnt,mcnt,bias):
    buf = np.array(fp32).astype(np.float32).tobytes()
    data = np.frombuffer(buf, dtype=np.uint32)[0]
    fp32_s = data>>31
    fp32_e = (data>>23)&0x0ff
    fp32_m = (data&0x07fffff)
    #print("fp32 s.e.m=%d, %d, %d"%(fp32_s, fp32_e, fp32_m))
    fp8_s = fp32_s
    fp8_e = fp32_e-127+bias
    fp8_m = ((fp32_m>>(22-mcnt))+1)>>1
    if fp8_m>= (1<<mcnt):
        fp8_m=0
        fp8_e+=1
    if fp8_e > (1<<ecnt)-1:
        fp8_e = (1<<ecnt)-1
    elif fp8_e < 0:
        fp8_e = 0
    #print("fp8 s.e.m=%d, %d, %d"%(fp8_s, fp8_e, fp8_m))
    fp8 = int((fp8_s<<7)|(fp8_e<<mcnt)|fp8_m)
    return fp8

def fp32_to_fp8_batch(fp32s, ecnt,mcnt,bias):
    buf = fp32s.astype(np.float32).tobytes()
    datas = np.frombuffer(buf, dtype=np.uint32)
    fp8s = np.zeros(len(fp32s)).astype(np.uint8)
    for i in range(len(datas)):
        data = datas[i]
        fp32_s = data>>31
        fp32_e = (data>>23)&0x0ff
        fp32_m = (data&0x07fffff)
        #print("fp32 s.e.m=%d, %d, %d"%(fp32_s, fp32_e, fp32_m))
        fp8_s = fp32_s
        fp8_e = fp32_e-127+bias
        fp8_m = ((fp32_m>>(22-mcnt))+1)>>1
        if fp8_m>= (1<<mcnt):
            fp8_m=0
            fp8_e+=1
        if fp8_e > (1<<ecnt)-1:
            fp8_e = (1<<ecnt)-1
        elif fp8_e < 0:
            fp8_e = 0
        #print("fp8 s.e.m=%d, %d, %d"%(fp8_s, fp8_e, fp8_m))
        fp8 = (fp8_s<<7)|(fp8_e<<mcnt)|fp8_m
        fp8s[i] = fp8
    return fp8s

def fp8_to_fp32(fp8, ecnt,mcnt,bias):
    fp8_s = fp8>>7
    fp8_e = (fp8&0x7f)>>mcnt
    fp8_m = fp8&((1<<mcnt)-1)

    fp32_s = fp8_s
    fp32_e = fp8_e-bias+127
    fp32_m = fp8_m<<(23-mcnt)

    fp32 = (fp32_s<<31)|(fp32_e<<23)|fp32_m
    buf = np.array(fp32).astype(np.uint32).tobytes()
    fp32 = np.frombuffer(buf, dtype=np.float32)[0]
    return fp32

def fill_fp8_data(mdl_type, lbody, data):
    if mdl_type ==TM_MDL_FP8_143:
        fp8s = fp32_to_fp8_batch(data, 4,3,TM_FP8_143_BIAS)
        lbody += struct.pack("%dB"%(fp8s.size),  *fp8s)
    elif mdl_type ==TM_MDL_FP8_152:
        fp8s = fp32_to_fp8_batch(data, 5,2,TM_FP8_152_BIAS)
        lbody += struct.pack("%dB"%(fp8s.size),  *fp8s)
    else:
        print("err mdl_type!")
        assert 0
    return lbody


############################### PACK FUNCTIONS #####################################
def pack_conv2d_dwconv2d(l, mdl_type):  #conv2d and dwconv2d
    lbody = b''
    if is_mdl_int(mdl_type):
        ms = l["i_scale"]
        mzp= l["i_zeropoint"]
        _os= l["o_scale"]
        _ozp=l["o_zeropoint"]
    w = l["weight"].transpose(0,3,1,2).flatten()  #co,ci,h,w
    b = l["bias"].copy() if 'bias' in l else np.zeros((l["out_shape"][-1],))
    kw= l["weight"].shape[2]
    kh= l["weight"].shape[1]
    # fuse mzp to bias #need deal with pad==same
    if is_mdl_int(mdl_type):
        maxk = l["weight"].shape[1]*l["weight"].shape[2]
        mi_c = l["in_shape"][-1] if l["name"] == "CONV_2D" else 1
        mo_c = l["out_shape"][-1]
        tmp = np.array([np.sum(w[c*mi_c*maxk:(c+1)*mi_c*maxk]) for c in range(mo_c)])
        b += (-mzp*tmp)
    lbody += struct.pack('B',  kw);             #kernel_w
    lbody += struct.pack('B',  kh);             #kernel_h
    lbody += struct.pack('B',  l["stride_w"]);  #stride_w
    lbody += struct.pack('B',  l["stride_h"]);  #stride_h
    lbody += struct.pack('B',  l["dilation_w_factor"]);#dilation_w
    lbody += struct.pack('B',  l["dilation_h_factor"]);#dilation_h
    lbody += struct.pack('H',  l["fused_activation_function"]); #0 none, 1 relu, 2 relu1, 3 relu6, 4 tanh, 5 sign_bit
    # padding: 0,same; 1,valid
    kernel_extent_w = l["dilation_w_factor"] * (kw - 1) + 1;
    kernel_extent_h = l["dilation_h_factor"] * (kh - 1) + 1;
    if l["padding"] == 0: #same
        wpad = kernel_extent_w + (l["in_shape"][2] - 1) // l["stride_w"] * l["stride_w"] - l["in_shape"][2];
        hpad = kernel_extent_h + (l["in_shape"][1] - 1) // l["stride_h"] * l["stride_h"] - l["in_shape"][1];
        #print("%d,%d,%d; %d; %d,%d\n"%(kernel_extent_w, (l["in_shape"][2] - 1) // l["stride_w"] * l["stride_w"], l["in_shape"][3], wpad,wpad//2,wpad - wpad//2))
        assert (wpad>=0 and hpad>=0)
        print("    padding same(T,B,L,R): %d,%d,%d,%d"%(hpad//2, hpad - hpad//2, wpad//2, wpad - wpad//2))
        lbody += struct.pack('B',  int(hpad//2));       #top
        lbody += struct.pack('B',  int(hpad - hpad//2));#bottom
        lbody += struct.pack('B',  int(wpad//2));          #left
        lbody += struct.pack('B',  int(wpad - wpad//2));#right
    elif l["padding"] == 1: #valid
        lbody += struct.pack('I',  0)
        print("    padding valid")
    elif l["padding"] == 2: #valid & fuse pad
        last_pad = l["pad"]
        print("    Fusing PAD and CONV/DWCONV valid")
        lbody += struct.pack('BBBB', last_pad[0], last_pad[1], last_pad[2], last_pad[3])
        print("    padding (T,B,L,R): %d,%d,%d,%d"%(last_pad[0], last_pad[1], last_pad[2], last_pad[3]))
    else:                  #same  #top,bottom,left,right
        print("unsupport padding!")
        assert 0

    lbody += struct.pack('I',  0 if l["name"] == "CONV_2D" else l["depth_multiplier"]);
    lbody += struct.pack('I',  0);#pad
    # cal ws&w&b oft
    ws_oft = LAYERHEAD_SIZE + len(lbody) + 12  #add 4 uint32 oft
    ws_size= (mo_c*4+7)//8*8 if is_mdl_int(mdl_type) else 0
    w_oft  = ws_oft + ws_size
    w_size = (w.size*unit_size+7)//8*8
    b_oft  = w_oft+w_size
    b_size = (b.size*bunit_size+7)//8*8

    lbody += struct.pack('I',  ws_oft);   #ws_oft
    lbody += struct.pack('I',  w_oft);    #w_oft
    lbody += struct.pack('I',  b_oft);    #b_oft
    assert len(lbody)%8 == 0
    # weight scale
    if is_mdl_int(mdl_type):
        ws = l["w_scale"]
        lbody += struct.pack("%df"%(ws.size), *ws)
        if ws_size!= ws.size*4:
            lbody += bytes(ws_size-ws.size*4) #align to 8bytes
        assert len(lbody)%8 == 0
    # weight
    if mdl_type == TM_MDL_INT8:
        lbody += w.astype(np.int8).tobytes()
    elif mdl_type == TM_MDL_INT16:
        print("INT16 TODO")
        assert 0
    elif mdl_type == TM_MDL_FP32:
        lbody += struct.pack("%df"%(w.size),  *w)
    elif mdl_type == TM_MDL_FP16:
        lbody += struct.pack("%de"%(w.size),  *w)
    elif mdl_type == TM_MDL_FP8_143:
        lbody = fill_fp8_data(mdl_type, lbody, w)
    elif mdl_type == TM_MDL_FP8_152:
        lbody = fill_fp8_data(mdl_type, lbody, w)
    else:
        print("unsupport mdl type %d"%mdl_type)
        assert 0
    if w_size!= w.size*unit_size:
        lbody += bytes(w_size-w.size*unit_size) #align to 8bytes
    assert len(lbody)%8 == 0
    #bias
    if (mdl_type == TM_MDL_FP8_143) or (mdl_type == TM_MDL_FP8_152):
        lbody = fill_fp8_data(mdl_type, lbody, b)
    else:
        lbody += struct.pack("%d"%(b.size)+b_type,  *b)
    if b_size!= b.size*bunit_size:
        lbody += bytes(b_size-b.size*bunit_size) #align to 8bytes
    assert len(lbody)%8 == 0
    return lbody

def pack_gap(l, mdl_type):
    if list(l["reduce_idx"]) != [0,1]:
        print("only support gap now")
        assert 0
    else:
        return b''

def pack_fc(l, mdl_type):
    lbody = b''
    if is_mdl_int(mdl_type):
        ms = l["i_scale"]
        mzp= l["i_zeropoint"]
        _os= l["o_scale"]
        _ozp=l["o_zeropoint"]
    mi_c = l["in_shape"][-1]
    mo_c = l["out_shape"][-1]
    w = l["weight"].flatten()  #co,ci
    b = l["bias"].copy() if 'bias' in l else np.zeros((mo_c,))
    if is_mdl_int(mdl_type):
        tmp = np.array([np.sum(w[c*mi_c:(c+1)*mi_c]) for c in range(mo_c)])
        b += (-mzp*tmp)
    # cal ws&w&b oft
    ws_oft = LAYERHEAD_SIZE + len(lbody) + 16  #add 4 uint32 oft
    ws_size= (mo_c*4+7)//8*8 if is_mdl_int(mdl_type) else 0
    w_oft  = ws_oft + ws_size
    w_size= (w.size*unit_size+7)//8*8
    b_oft = w_oft+w_size
    b_size= (b.size*bunit_size+7)//8*8

    lbody += struct.pack('I',  ws_oft);   #ws_oft
    lbody += struct.pack('I',  w_oft);    #w_oft
    lbody += struct.pack('I',  b_oft);    #b_oft
    lbody += struct.pack('I',  0);        #reserve, align 8
    assert len(lbody)%8 == 0

    # weight scale
    if is_mdl_int(mdl_type):
        ws = l["w_scale"]
        lbody += struct.pack("%df"%(ws.size), *ws)
        if ws_size!= ws.size*4:
            lbody += bytes(ws_size-ws.size*4) #align to 8bytes
        assert len(lbody)%8 == 0
    # weight
    if mdl_type == TM_MDL_INT8:
        lbody += w.astype(np.int8).tobytes()
    elif mdl_type == TM_MDL_INT16:
        print("INT16 TODO")
        assert mdl_type!=TM_MDL_INT16
    elif mdl_type == TM_MDL_FP32:
        lbody += struct.pack("%df"%(w.size),  *w)
    elif mdl_type == TM_MDL_FP16:
        lbody += struct.pack("%de"%(w.size),  *w)
    elif mdl_type == TM_MDL_FP8_143:
        lbody = fill_fp8_data(mdl_type, lbody, w)
    elif mdl_type == TM_MDL_FP8_152:
        lbody = fill_fp8_data(mdl_type, lbody, w)
    else:
        print("unsupport mdl type %d"%mdl_type)
        assert 0
    if w_size!= w.size*unit_size:
        lbody += bytes(w_size-w.size*unit_size) #align to 8bytes
    assert len(lbody)%8 == 0
    #bias
    b=b.astype(b_type_np)
    if (mdl_type == TM_MDL_FP8_143) or (mdl_type == TM_MDL_FP8_152):
        lbody = fill_fp8_data(mdl_type, lbody, b)
    else:
        lbody += struct.pack("%d"%(b.size)+b_type,  *b)
    if b_size!= b.size*bunit_size:
        lbody += bytes(b_size-b.size*bunit_size) #align to 8bytes

    assert len(lbody)%8 == 0
    return lbody

def pack_softmax(l, mdl_type):
    return b''

def pack_reshape(l, mdl_type):
    return b''

############################### PACK FUNCTIONS #####################################
def pack_tmdl(layers, mdl_name, mdl_type, out_deq, in_dims, out_dims, write_c_header=True):
    global unit_size,w_type,b_type,b_type_np,bunit_size
    #mdl_name = "mnist.tmodel"
    fw = open(mdl_name, "wb")
    if is_mdl_float(mdl_type) and layers[0]["quant"]:
        print("quant type unmatch with tflite type!")
        exit()
    elif is_mdl_int(mdl_type) and not layers[0]["quant"]:
        print("quant type unmatch with tflite type!")
        exit()
    # cfg
    #mdl_type  = quant_type
    #out_deq   = 1  #output do dequant
    input_cnt = 1
    output_cnt= 1
    layer_cnt = len(layers)
    buf_size  = cal_buf_size(layers, mdl_type, out_deq)
    sub_size  = 0
    in_dims   = shape2dims(in_dims)
    out_dims  = shape2dims(out_dims)

    unit_size = unit_sizes[mdl_type]
    w_type    = w_types[mdl_type]
    b_type    = b_types[mdl_type]
    b_type_np = b_types_np[mdl_type]
    bunit_size= bunit_sizes[mdl_type]

    # head
    print("================ pack model head ================")
    model_size = 0
    head  = b'MAIX'
    head += struct.pack('B',  mdl_type);  print("mdl_type   =%d"%mdl_type)
    head += struct.pack('B',  out_deq);   print("out_deq    =%d"%out_deq)
    head += struct.pack('H',  input_cnt); print("input_cnt  =%d"%input_cnt)
    head += struct.pack('H',  output_cnt);print("output_cnt =%d"%output_cnt)
    head += struct.pack('H',  layer_cnt); print("layer_cnt  =%d"%layer_cnt)
    head += struct.pack('I',  buf_size);  print("buf_size   =%d"%buf_size)
    head += struct.pack('I',  sub_size);  print("sub_size   =%d"%sub_size)
    head += struct.pack('4H', *in_dims);  print("in_dims    =",in_dims)
    head += struct.pack('4H', *out_dims); print("out_dims   =",out_dims)
    head += bytes(28)
    #print(head)
    assert len(head)%8 == 0   #print("head not align on 8byte!")
    fw.write(head)
    model_size += len(head)

    # layers
    print("================   pack layers   ================")
    out_oft = 0
    out_flag = 0
    out_size = np.prod(in_dims[1:])*unit_size
    layer_sizes = []
    for index in range(len(layers)):
        l  = layers[index]
        print(l["name"])
        assert l["name"] in layername2type  #print("layertype not support!")
        tmp = l["in_shape"][1:]; in_dims = [len(tmp)] + [1]*(3-len(tmp)); in_dims.extend(tmp)
        tmp = l["out_shape"][1:]; out_dims = [len(tmp)] + [1]*(3-len(tmp)); out_dims.extend(tmp)
        print("   ",in_dims, out_dims)

        # layer head
        layer_type = layername2type[l["name"]]
        if l["is_output"]:
            if out_flag == 0:
                print("    OUTPUT!"); out_flag = 1
            else:
                print("only support 1 output")
                assert 0

        layer_size = 0  #dummy
        in_size = out_size
        if (mdl_type != TM_MDL_FP32 and l["is_output"] and out_deq):  #reserve float place for deq #fp16 also need "deq"
            out_size = align8(np.prod(out_dims[1:])*unit_size) + align8(np.prod(out_dims[1:])*4)
        elif (l["name"] == "SOFTMAX"):    #reserve float place for middle
            out_size = align8(np.prod(out_dims[1:])*4)
        else:
            out_size = align8(np.prod(out_dims[1:])*unit_size)

        in_oft     = out_oft
        if (l["name"] == "RESHAPE"): # inplace
            out_oft= in_oft
        else:
            out_oft    = 0 if out_oft != 0 else buf_size-out_size
        print("    in_oft:%d, size:%d;  out_oft:%d, size:%d"%(in_oft, in_size, out_oft, out_size))
        if mdl_type == TM_MDL_INT8 or mdl_type == TM_MDL_INT16:
            in_s  = l["i_scale"]; in_zp = int(l["i_zeropoint"])
            out_s = l["o_scale"]; out_zp= int(l["o_zeropoint"])
        else:
            in_s  = 1; in_zp = 0;
            out_s = 1; out_zp= 0;

        lh = bytearray(0)
        lh += struct.pack('H',  layer_type);
        lh += struct.pack('H',  l["is_output"]);
        lh += struct.pack('I',  layer_size);
        lh += struct.pack('I',  in_oft);
        lh += struct.pack('I',  out_oft);
        lh += struct.pack('4H', *in_dims);
        lh += struct.pack('4H', *out_dims);
        lh += struct.pack('f',  in_s);  #TODO: fast scale
        lh += struct.pack('f' if is_mdl_float(mdl_type) else 'i',  in_zp)
        lh += struct.pack('f',  out_s);
        lh += struct.pack('f' if is_mdl_float(mdl_type) else 'i',  out_zp);
        #print(lh)
        assert len(lh) == LAYERHEAD_SIZE   #print("layer head not align on 8byte!")

        # layer body
        if l["name"] == "CONV_2D" or l["name"] == "DEPTHWISE_CONV_2D":
            lbody = pack_conv2d_dwconv2d(l, mdl_type)
        elif l["name"] == "MEAN":
            lbody = pack_gap(l, mdl_type)
        elif l["name"] == "FULLY_CONNECTED":
            lbody = pack_fc(l, mdl_type)
        elif l["name"] == "SOFTMAX":
            lbody = pack_softmax(l, mdl_type)
        elif l["name"] == "RESHAPE":
            lbody = pack_reshape(l, mdl_type)
        else:
            print("unsupport layer type %s"%l["name"])
            assert 0

        # fill layer size
        layer_size = len(lh)+len(lbody)
        lh[4:8] = struct.pack("I", layer_size)
        print("    layer_size=%d"%layer_size)
        layer_sizes.append(layer_size)
        #write to file
        fw.write(lh)
        fw.write(lbody)
        model_size += (len(lh)+len(lbody))

    print("================    pack done!   ================")
    fw.close()
    # write c header file
    if write_c_header:
        hmdl = ".".join(mdl_name.split(".")[:-1])+".h"
        fr=open(mdl_name, "rb")
        data = fr.read()
        fr.close()
        with open(hmdl, "w", encoding="utf-8") as fw:
            fw.writelines("#ifndef __MODEL_FILE__H\r\n")
            fw.writelines("#define __MODEL_FILE__H\r\n\r\n")
            fw.writelines("#include <stdint.h>\r\n")
            fw.writelines("#define MDL_BUF_LEN (%d)\r\n"%buf_size)
            fw.writelines("#define LBUF_LEN (%d)\r\n"%(MDLBINHEAD_SIZE+max(layer_sizes)))
            fw.writelines("const uint8_t mdl_data[%d]={\\\r\n\t"%(len(data)))
            for i in range(len(data)):
                fw.writelines("0x%02x, "%(data[i]))
                if i%16 == 15:
                    fw.writelines("\r\n\t")
            fw.writelines("\r};\r\n")
            fw.writelines("\r\n#endif\r\n")

    print("    model  size %.1fKB (%d B) FLASH"%(model_size/1024, model_size))
    print("    buffer size %.1fKB (%d B) RAM"%(buf_size/1024, buf_size))
    print("    single layer mode subbuff size %.1fKB (%d+%d=%d B) RAM"%\
        ((MDLBINHEAD_SIZE+max(layer_sizes))/1024, MDLBINHEAD_SIZE, max(layer_sizes), MDLBINHEAD_SIZE+max(layer_sizes)))
    print("Saved to %s, %s" % (mdl_name, hmdl))
    #!ls -lh $mdl_name

def tflite2tmdl(tflite_name, tmdl_name, mdl_type, out_deq, in_dims, out_dims, write_c_header=True, log_func=print):
    layers = read_tflite(tflite_name, log_func=log_func)
    pack_tmdl(layers, tmdl_name, mdl_type, out_deq, in_dims, out_dims, write_c_header=write_c_header)

#def print_usage():
#    print("Usage: python3 tflite2tmdl.py tflite_name tmdl_name mdl_type out_deq in_dims out_dims")
#    print("       mdl_type: fp32, int8, int16, fp16, fp8_143, fp8_152")
#    print("       out_deq: if enable output dequant")
#    print("       in_dims,out_dims: dims except batch dim, max 3dims")
#    print("       currently only support single input/output convert")


# python3 tflite2tmdl.py tflite/mnist_dw_f.tflite tmdl/mnist_dw_fp16.tmdl fp16 1 28,28,1 10
# python3 tflite2tmdl.py tflite/mnist_dw_q.tflite tmdl/mnist_dw_q.tmdl int8 1 28,28,1 10
# python3 tflite2tmdl.py tflite/mbnet_f.tflite tmdl/mbnet_f.tmdl fp32 1 128,128,3 1000
# python3 tflite2tmdl.py tflite/mbnet_q.tflite tmdl/mbnet_q.tmdl int8 1 128,128,3 1000
# python3 tflite2tmdl.py tflite/mbnet_f.tflite tmdl/mbnet_fp16.tmdl fp16 1 128,128,3 1000
# python3 tflite2tmdl.py tflite/mnist_valid_f.tflite tmdl/mbnet_fp8.tmdl fp8_152 1 28,28,1 10
# python3 tflite2tmdl.py tflite/mbnet_f.tflite tmdl/mbnet_fp8.tmdl fp8_152 1 128,128,3 1000
mdl_type_dict={"fp32":TM_MDL_FP32, "int8":TM_MDL_INT8, "int16":TM_MDL_INT16, "fp16":TM_MDL_FP16, "fp8_143":TM_MDL_FP8_143, "fp8_152":TM_MDL_FP8_152}
#if __name__ == '__main__':
#    if len(sys.argv) != 7:
#        print_usage()
#        exit()
#
#    tflite_name = sys.argv[1]
#    tmdl_name   = sys.argv[2]
#    mdl_type    = mdl_type_dict[sys.argv[3]]
#    out_deq     = int(sys.argv[4])
#    in_dims     = sys.argv[5]
#    out_dims    = sys.argv[6]
#
#    in_dims  = in_dims.split(",")
#    in_dims  = [int(i) for i in in_dims]
#    out_dims = out_dims.split(",")
#    out_dims = [int(i) for i in out_dims]
#    tflite2tmdl(tflite_name, tmdl_name, mdl_type, out_deq, in_dims, out_dims)
```

```python
tflite_name = "models/skin-disease-model.tflite"
tmdl_name = "models/skin.tmdl"
mdl_type = mdl_type_dict["fp32"]
out_deq = 1
in_dims = [int(i) for i in "512,512,3".split(",")]
out_dims = [int(i) for i in "6".split(",")]
tflite2tmdl(tflite_name, tmdl_name, mdl_type, 1, in_dims, out_dims, write_c_header=True)
```


```output
tflite_name = "models/skin-disease-model.tflite"
tmdl_name = "models/skin.tmdl"
mdl_type = mdl_type_dict["fp32"]
out_deq = 1
in_dims = [int(i) for i in "512,512,3".split(",")]
out_dims = [int(i) for i in "6".split(",")]
tflite2tmdl(tflite_name, tmdl_name, mdl_type, 1, in_dims, out_dims, write_c_header=True)
```

## Transfer the model and build an Android APK

Make a copy of the template repository:

https://github.com/AgoeZero/lambdanative-skin-disease-detector

Update the file SkinDiseaseDetector/skin.h
with your trained model.

Change the classes to match the current data set in:

- https://github.com/AgoeZero/lambdanative-skin-disease-detector/blob/main/SkinDiseaseDetector/main.scm#L53-L64
- https://github.com/AgoeZero/lambdanative-skin-disease-detector/blob/main/SkinDiseaseDetector/main.c#L52-L61

Change the image width and image height to 512 and 512 in:

- https://github.com/AgoeZero/lambdanative-skin-disease-detector/blob/main/SkinDiseaseDetector/main.c#L48-L49

Change the loop/array size upper bound to 6 in:

- https://github.com/AgoeZero/lambdanative-skin-disease-detector/blob/main/SkinDiseaseDetector/main.c#L63
- https://github.com/AgoeZero/lambdanative-skin-disease-detector/blob/main/SkinDiseaseDetector/main.c#L229
- https://github.com/AgoeZero/lambdanative-skin-disease-detector/blob/main/SkinDiseaseDetector/main.c#L259

Commit your changes and wait for the
apk file to be built.  Then test the application.


::::::::::::::::::::::::::::::::::::: keypoints 

- Training data has important implications for what can be classified
- Mobile applications can help in diagnosis, but care is also needed in developing and using them appropriately

::::::::::::::::::::::::::::::::::::::::::::::::

