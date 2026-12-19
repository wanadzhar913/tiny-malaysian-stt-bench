"""Build FP32 and re-quantized dynamic-INT8 ONNX models from Scicom's shipped int8 ONNX.

Scicom only ships int8 ONNX (ORT dynamic quantization: DynamicQuantizeLinear + MatMulInteger).
FP32 is reconstructed by folding the int8 weights back to float (W = (Wq - zp) * scale) and replacing
DynamicQuantizeLinear/MatMulInteger/Cast/Mul with a plain float MatMul.  Dynamic INT8 is then produced
with onnxruntime.quantization.quantize_dynamic (MatMul+Gather, QInt8, as the shipped models do).
"""

import os

import numpy as np
import onnx
from onnx import helper
from onnx import numpy_helper as nh
from onnxruntime.quantization import QuantType, quantize_dynamic

SRC = {"CTC": ["model"], "Transducer": ["encoder", "decoder", "joiner"]}


def to_fp32(src, dst):
    m = onnx.load(src)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    nodes = list(g.node)
    prod = {o: n for n in nodes for o in n.output}
    cons = {}
    for n in nodes:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    remove, new_nodes_mm, new_inits = set(), [], []
    for n in nodes:
        if n.op_type == "MatMulInteger":
            a_q, w_q, _a_zp, w_zp = n.input
            dql = prod[a_q]
            assert dql.op_type == "DynamicQuantizeLinear"
            x = dql.input[0]
            cast = cons[n.output[0]][0]
            assert cast.op_type == "Cast"
            mul = cons[cast.output[0]][0]
            assert mul.op_type == "Mul"
            sm = prod[mul.input[1]]
            assert sm.op_type == "Mul"
            wscale = next(i for i in sm.input if i in inits)
            W = nh.to_array(inits[w_q]).astype(np.float32)
            zp = nh.to_array(inits[w_zp]).astype(np.float32)
            s = nh.to_array(inits[wscale]).astype(np.float32)
            Wf = (W - zp) * s
            wname = w_q.replace("_quantized", "_fp32")
            new_inits.append(nh.from_array(Wf, wname))
            new_nodes_mm.append(
                helper.make_node(
                    "MatMul", [x, wname], [mul.output[0]], name=n.name + "_fp32"
                )
            )
            remove.update(id(z) for z in (cast, mul, sm))
        elif n.op_type == "DequantizeLinear":
            gth = prod[n.input[0]]
            assert gth.op_type == "Gather" and gth.input[0] in inits
            q = nh.to_array(inits[gth.input[0]]).astype(np.float32)
            s_ = nh.to_array(inits[n.input[1]]).astype(np.float32)
            zp = nh.to_array(inits[n.input[2]]).astype(np.float32)
            fname = gth.input[0].replace("_quantized", "_fp32")
            new_inits.append(nh.from_array((q - zp) * s_, fname))
            gth.input[0] = fname
            gth.output[0] = n.output[0]
            remove.add(id(n))
    repl = {
        id(n): nn
        for n, nn in zip(
            [n for n in nodes if n.op_type == "MatMulInteger"], new_nodes_mm
        )
    }
    out = []
    for n in nodes:
        if id(n) in repl:
            out.append(repl[id(n)])
        elif id(n) in remove:
            continue
        else:
            out.append(n)
    used = {i for n in out for i in n.input} | {o.name for o in g.output}
    for n in out:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                for sn in a.g.node:
                    used |= set(sn.input)
    out = [
        n
        for n in out
        if not (n.op_type == "DynamicQuantizeLinear" and not (set(n.output) & used))
    ]
    ordered = out
    used = {i for n in out for i in n.input} | {o.name for o in g.output}
    for n in out:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                for sn in a.g.node:
                    used |= set(sn.input)
    del g.node[:]
    g.node.extend(ordered)
    keep_inits = [
        i
        for i in g.initializer
        if i.name in used or i.name in {o.name for o in g.output}
    ] + new_inits
    del g.initializer[:]
    g.initializer.extend(keep_inits)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def main():
    for name, parts in SRC.items():
        os.makedirs(f"models/{name}_fp32", exist_ok=True)
        os.makedirs(f"models/{name}_dyn", exist_ok=True)
        for p in parts:
            to_fp32(f"models/{name}/{p}.int8.onnx", f"models/{name}_fp32/{p}.onnx")
            quantize_dynamic(
                f"models/{name}_fp32/{p}.onnx",
                f"models/{name}_dyn/{p}.int8.onnx",
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["MatMul", "Gather"],
            )
        for d in (f"models/{name}_fp32", f"models/{name}_dyn"):
            os.system(f"cp models/{name}/tokens.txt {d}/")
        print(name, "done")


main()
