// GigaChat 3.1 Lightning (DeepSeek-V3 architecture, MLA attention) for the on-device engine.
// Ported from Python mlx-lm models/deepseek_v3.py + mla.py (the checkpoint is converted by mlx_lm.convert,
// so attention uses the absorbed embed_q / unembed_out form). Routed experts run through ExpertEngine.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct GigaConfig: Codable, Sendable {
    var vocabSize: Int, hiddenSize: Int, intermediateSize: Int, moeIntermediateSize: Int
    var numHiddenLayers: Int, numAttentionHeads: Int
    var nSharedExperts: Int?, nRoutedExperts: Int
    var routedScalingFactor: Float, kvLoraRank: Int, qLoraRank: Int?
    var qkRopeHeadDim: Int, vHeadDim: Int, qkNopeHeadDim: Int
    var nGroup: Int, topkGroup: Int, numExpertsPerTok: Int, firstKDenseReplace: Int
    var maxPositionEmbeddings: Int, rmsNormEps: Float, ropeTheta: Float
    var ropeScaling: [String: StringOrNumber]?
    var attentionBias: Bool, normTopkProb: Bool
    var quantization: LingConfig.Quant

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size", hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size", numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads", nSharedExperts = "n_shared_experts"
        case nRoutedExperts = "n_routed_experts", routedScalingFactor = "routed_scaling_factor"
        case kvLoraRank = "kv_lora_rank", qLoraRank = "q_lora_rank", qkRopeHeadDim = "qk_rope_head_dim"
        case vHeadDim = "v_head_dim", qkNopeHeadDim = "qk_nope_head_dim", nGroup = "n_group"
        case topkGroup = "topk_group", numExpertsPerTok = "num_experts_per_tok"
        case firstKDenseReplace = "first_k_dense_replace", maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta", ropeScaling = "rope_scaling"
        case attentionBias = "attention_bias", normTopkProb = "norm_topk_prob", quantization
    }
}

/// mla.QuantizedMultiLinear: per-head quantized matmul, weight [heads, out, in].
class QMultiLinear: Module {
    let groupSize: Int, bits: Int
    var weight: MLXArray
    var scales: MLXArray
    var biases: MLXArray

    init(inDims: Int, outDims: Int, heads: Int, groupSize: Int, bits: Int) {
        self.groupSize = groupSize; self.bits = bits
        weight = MLXArray.zeros([heads, outDims, inDims * bits / 32], dtype: .uint32)
        scales = MLXArray.zeros([heads, outDims, inDims / groupSize], dtype: .bfloat16)
        biases = MLXArray.zeros([heads, outDims, inDims / groupSize], dtype: .bfloat16)
    }

    func callAsFunction(_ x: MLXArray, transpose: Bool = true) -> MLXArray {
        quantizedMM(x, weight, scales: scales, biases: biases, transpose: transpose, groupSize: groupSize, bits: bits)
    }
}

class GigaAttention: Module {
    let heads: Int, nope: Int, ropeDim: Int, kvRank: Int, qHead: Int
    var scale: Float
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvA: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvANorm: RMSNorm
    @ModuleInfo(key: "embed_q") var embedQ: QMultiLinear
    @ModuleInfo(key: "unembed_out") var unembedOut: QMultiLinear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    let rope: RoPELayer

    init(_ c: GigaConfig) {
        heads = c.numAttentionHeads; nope = c.qkNopeHeadDim; ropeDim = c.qkRopeHeadDim; kvRank = c.kvLoraRank
        qHead = c.qkNopeHeadDim + c.qkRopeHeadDim
        var sc = pow(Double(qHead), -0.5)  // Python computes this in double, rounds once
        precondition(c.qLoraRank == nil, "q_lora_rank not supported")
        _qProj.wrappedValue = Linear(c.hiddenSize, heads * qHead, bias: false)
        _kvA.wrappedValue = Linear(c.hiddenSize, kvRank + ropeDim, bias: c.attentionBias)
        _kvANorm.wrappedValue = RMSNorm(dimensions: kvRank, eps: 1e-6)
        let q = c.quantization
        _embedQ.wrappedValue = QMultiLinear(inDims: nope, outDims: kvRank, heads: heads, groupSize: q.groupSize, bits: q.bits)
        _unembedOut.wrappedValue = QMultiLinear(inDims: kvRank, outDims: c.vHeadDim, heads: heads, groupSize: q.groupSize, bits: q.bits)
        _oProj.wrappedValue = Linear(heads * c.vHeadDim, c.hiddenSize, bias: c.attentionBias)
        if let rs = c.ropeScaling, let m = rs["mscale_all_dim"]?.asFloat(), m != 0,
           let f = rs["factor"]?.asFloat(), f > 1 {
            let s = 0.1 * Double(m) * Foundation.log(Double(f)) + 1.0
            sc = sc * s * s
        }
        scale = Float(sc)
        rope = initializeRope(dims: ropeDim, base: c.ropeTheta, traditional: true,
                              scalingConfig: c.ropeScaling, maxPositionEmbeddings: c.maxPositionEmbeddings)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: KVCache) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        let dbg = ProcessInfo.processInfo.environment["GIGA_DEBUG"] != nil && cache.offset == 0 && L > 1
        func show(_ tag: String, _ a: MLXArray) {
            guard dbg else { return }
            let f = a.asType(.float32); eval(f)
            print("[dbg]   \(tag) \(a.shape) sum \(f.sum().item(Float.self)) v0 \(f.reshaped(-1)[0 ..< 3].asArray(Float.self))")
        }
        let q = qProj(x).reshaped(B, L, heads, qHead).transposed(0, 2, 1, 3)
        show("q", q)
        let qs = split(q, indices: [nope], axis: -1)
        var qNope = qs[0], qPe = qs[1]
        let ckv = split(kvA(x), indices: [kvRank], axis: -1)
        var kPe = ckv[1].reshaped(B, L, 1, ropeDim).transposed(0, 2, 1, 3)
        var latent = kvANorm(ckv[0])
        let off = cache.ropeOffset
        qPe = applyRotaryPosition(rope, to: qPe, offset: off)
        kPe = applyRotaryPosition(rope, to: kPe, offset: off)
        show("latent", latent); show("qPe", qPe); show("kPe", kPe)
        latent = expandedDimensions(latent, axis: 1)
        (latent, kPe) = cache.update(keys: latent, values: kPe)
        var pe = matmul(qPe * scale, kPe.swappedAxes(-1, -2))
        show("pe", pe)
        if let mask {
            pe = MLX.where(mask, pe, MLXArray(Float(-3.3895313892515355e38)).asType(pe.dtype))
        }
        let k: MLXArray, v: MLXArray
        if L == 1 {
            qNope = embedQ(qNope)
            k = latent; v = latent
        } else {
            k = embedQ(latent, transpose: false)
            v = unembedOut(latent)
        }
        show("k", k); show("v", v)
        var o = MLXFast.scaledDotProductAttention(queries: qNope, keys: k, values: v, scale: scale, mask: .array(pe))
        show("sdpa", o)
        if L == 1 { o = unembedOut(o) }
        return oProj(o.transposed(0, 2, 1, 3).reshaped(B, L, -1))
    }
}

class GigaMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    init(_ h: Int, _ i: Int) {
        _gate.wrappedValue = Linear(h, i, bias: false)
        _up.wrappedValue = Linear(h, i, bias: false)
        _down.wrappedValue = Linear(i, h, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { down(compiledSiluProduct(gate(x), up(x))) }
}

/// deepseek_v3.MoEGate + group_expert_select (n_group 1 here; groups handled for completeness).
class GigaGate: Module {
    let topK: Int, nGroup: Int, topkGroup: Int, scaling: Float, norm: Bool
    var weight: MLXArray
    @ModuleInfo(key: "e_score_correction_bias") var bias: MLXArray

    init(_ c: GigaConfig) {
        topK = c.numExpertsPerTok; nGroup = c.nGroup; topkGroup = c.topkGroup
        scaling = c.routedScalingFactor; norm = c.normTopkProb
        weight = MLXArray.zeros([c.nRoutedExperts, c.hiddenSize], dtype: .bfloat16)
        _bias.wrappedValue = MLXArray.zeros([c.nRoutedExperts], dtype: .float32)
    }

    func select(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let orig = sigmoid(matmul(x, weight.T).asType(.float32))
        var s = orig + bias
        if nGroup > 1 {
            s = unflatten(s, axis: -1, shape: [nGroup, -1])
            let g = top(s, k: 2, axis: -1).sum(axis: -1, keepDims: true)
            let k = nGroup - topkGroup
            let gi = argPartition(g, kth: k - 1, axis: -2)[.ellipsis, ..<k, 0...]
            s = putAlong(s, stopGradient(gi), values: MLXArray(Float(0)), axis: -2)
            s = flattened(s, start: -2, end: -1)
        }
        let inds = stopGradient(argPartition(-s, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        var w = takeAlong(orig, inds, axis: -1)
        if topK > 1 && norm { w = w / w.sum(axis: -1, keepDims: true) }
        w = w * scaling
        return (inds, w)
    }

    func choiceScores(_ x: MLXArray) -> MLXArray { sigmoid(matmul(x, weight.T).asType(.float32)) + bias }
}

class GigaMoE: Module, UnaryLayer, MoEBlock {
    @ModuleInfo(key: "gate") var gate: GigaGate
    @ModuleInfo(key: "shared_experts") var shared: GigaMLP?
    var lid = 0
    weak var engine: ExpertEngine?

    init(_ c: GigaConfig) {
        _gate.wrappedValue = GigaGate(c)
        _shared.wrappedValue = c.nSharedExperts.map { GigaMLP(c.hiddenSize, c.moeIntermediateSize * $0) }
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { engine!.moe(self, x) }
    func select(_ x: MLXArray) -> (inds: MLXArray, scores: MLXArray) { gate.select(x) }
    func choiceScores(_ x: MLXArray) -> MLXArray { gate.choiceScores(x) }
    func sharedOut(_ x: MLXArray) -> MLXArray? { shared.map { $0(x) } }
}

class GigaBlock: Module {
    @ModuleInfo(key: "self_attn") var attn: GigaAttention
    @ModuleInfo(key: "mlp") var mlp: Module & UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm

    init(_ c: GigaConfig, layer: Int) {
        _attn.wrappedValue = GigaAttention(c)
        _mlp.wrappedValue = layer >= c.firstKDenseReplace ? GigaMoE(c) : GigaMLP(c.hiddenSize, c.intermediateSize)
        _inNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: KVCache) -> MLXArray {
        let h = x + attn(inNorm(x), mask: mask, cache: cache)
        return h + mlp(postNorm(h))
    }
}

class GigaInner: Module {
    let layers: [GigaBlock]
    let norm: RMSNorm
    var embed: FlashEmbedding?
    init(_ c: GigaConfig) {
        layers = (0 ..< c.numHiddenLayers).map { GigaBlock(c, layer: $0) }
        norm = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }
}

class GigaModel: Module, ChatLM {
    let model: GigaInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear
    let config: GigaConfig

    init(_ c: GigaConfig) {
        config = c; model = GigaInner(c)
        _lmHead.wrappedValue = Linear(c.hiddenSize, c.vocabSize, bias: false)
    }

    func callAsFunction(_ ids: MLXArray, cache: [KVCache]) -> MLXArray {
        var h = model.embed!(ids)
        let L = h.dim(1)
        var mask: MLXArray? = nil
        if L > 1 {  // base.create_causal_mask(N, offset), boolean
            let off = cache[0].offset
            let r = MLXArray(Int32(0) ..< Int32(off + L)), l = MLXArray(Int32(off) ..< Int32(off + L))
            mask = l.expandedDimensions(axis: 1) .>= r.expandedDimensions(axis: 0)
        }
        let dbg = ProcessInfo.processInfo.environment["GIGA_DEBUG"] != nil
        func show(_ tag: String, _ a: MLXArray) {
            let f = a.asType(.float32); eval(f)
            print("[dbg] \(tag) sum \(f.sum().item(Float.self)) absmax \(abs(f).max().item(Float.self)) v0 \(f.reshaped(-1)[0 ..< 3].asArray(Float.self))")
        }
        if dbg { show("embed", h) }
        for (i, b) in model.layers.enumerated() {
            if dbg && i < 2 {
                let xn = b.inNorm(h)
                let att = b.attn(xn, mask: mask, cache: cache[i]); show("L\(i).attn", att)
                let h2 = h + att
                let m = b.mlp(b.postNorm(h2)); show("L\(i).mlp", m)
                h = h2 + m
            } else {
                h = b(h, mask: mask, cache: cache[i])
            }
            if dbg { show("L\(i)", h) }
        }
        return lmHead(model.norm(h))
    }

    var numLayers: Int { model.layers.count }
    var moeBlocks: [MoEBlock] { model.layers.compactMap { $0.mlp as? GigaMoE } }
    var moePostNorms: [MLXArray] { model.layers.filter { $0.mlp is GigaMoE }.map { $0.postNorm.weight } }
    func setEmbedding(_ e: FlashEmbedding) { model.embed = e }
    var spec: EngineSpec {
        EngineSpec(numExperts: config.nRoutedExperts, topK: config.numExpertsPerTok, hidden: config.hiddenSize,
                   moeInter: config.moeIntermediateSize, groupSize: config.quantization.groupSize,
                   bits: config.quantization.bits, firstMoELayer: config.firstKDenseReplace)
    }
}
