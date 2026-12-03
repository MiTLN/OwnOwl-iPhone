// Ling-mini-2.0 (Bailing MoE) for the on-device engine.
// Attention, dense MLP and config are taken from mlx-swift-lm's BailingMoe.swift (MIT).
// Differences: the router reproduces Python mlx-lm / the reference implementation (expert weights come
// from the un-biased sigmoid scores), the routed experts run through ExpertEngine (slot pool on flash),
// and the token embedding is read row by row from flash.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct LingConfig: Codable, Sendable {
    var hiddenSize: Int
    var intermediateSize: Int
    var moeIntermediateSize: Int
    var numExperts: Int
    var numSharedExperts: Int
    var normTopkProb: Bool
    var attentionHeads: Int
    var numExpertsPerToken: Int
    var hiddenLayers: Int
    var kvHeads: Int
    var rmsNormEps: Float
    var ropeTheta: Float
    var vocabularySize: Int
    var firstKDenseReplace: Int
    var ropeScaling: [String: StringOrNumber]? = nil
    var useBias: Bool = false
    var useQKVBias: Bool = false
    var useQKNorm: Bool = false
    var partialRotaryFactor: Float = 1.0
    var routedScalingFactor: Float = 1.0
    var nGroup: Int = 1
    var topkGroup: Int = 4
    var moeSharedExpertIntermediateSize: Int? = nil
    var quantization: Quant

    struct Quant: Codable, Sendable { var groupSize: Int; var bits: Int
        enum CodingKeys: String, CodingKey { case groupSize = "group_size", bits }
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size", numExperts = "num_experts"
        case numSharedExperts = "num_shared_experts", normTopkProb = "norm_topk_prob"
        case attentionHeads = "num_attention_heads", numExpertsPerToken = "num_experts_per_tok"
        case hiddenLayers = "num_hidden_layers", kvHeads = "num_key_value_heads"
        case rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta", vocabularySize = "vocab_size"
        case firstKDenseReplace = "first_k_dense_replace", ropeScaling = "rope_scaling"
        case useBias = "use_bias", useQKVBias = "use_qkv_bias", useQKNorm = "use_qk_norm"
        case partialRotaryFactor = "partial_rotary_factor", routedScalingFactor = "routed_scaling_factor"
        case nGroup = "n_group", topkGroup = "topk_group"
        case moeSharedExpertIntermediateSize = "moe_shared_expert_intermediate_size"
        case quantization
    }
}

class LingAttention: Module {
    let heads: Int, kvHeads: Int, headDim: Int, scale: Float
    @ModuleInfo(key: "query_key_value") var qkv: Linear
    @ModuleInfo(key: "dense") var wo: Linear
    @ModuleInfo(key: "query_layernorm") var qNorm: RMSNorm?
    @ModuleInfo(key: "key_layernorm") var kNorm: RMSNorm?
    let rope: RoPELayer

    init(_ a: LingConfig) {
        heads = a.attentionHeads; kvHeads = a.kvHeads; headDim = a.hiddenSize / a.attentionHeads
        scale = pow(Float(headDim), -0.5)
        _qkv.wrappedValue = Linear(a.hiddenSize, (heads + 2 * kvHeads) * headDim, bias: a.useQKVBias)
        _wo.wrappedValue = Linear(heads * headDim, a.hiddenSize, bias: a.useBias)
        _qNorm.wrappedValue = a.useQKNorm ? RMSNorm(dimensions: headDim, eps: a.rmsNormEps) : nil
        _kNorm.wrappedValue = a.useQKNorm ? RMSNorm(dimensions: headDim, eps: a.rmsNormEps) : nil
        rope = initializeRope(dims: Int(Float(headDim) * a.partialRotaryFactor), base: a.ropeTheta,
                              traditional: false, scalingConfig: a.ropeScaling, maxPositionEmbeddings: nil)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        let qSize = heads * headDim, kSize = kvHeads * headDim
        let s = split(qkv(x), indices: [qSize, qSize + kSize], axis: -1)
        var q = s[0].reshaped(B, L, heads, -1), k = s[1].reshaped(B, L, kvHeads, -1)
        if let qNorm { q = qNorm(q) }
        if let kNorm { k = kNorm(k) }
        q = q.transposed(0, 2, 1, 3); k = k.transposed(0, 2, 1, 3)
        let v = s[2].reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)
        let off = cache?.ropeOffset
        q = applyRotaryPosition(rope, to: q, offset: off)
        k = applyRotaryPosition(rope, to: k, offset: off)
        let o = attentionWithCacheUpdate(queries: q, keys: k, values: v, cache: cache, scale: scale, mask: mask)
            .transposed(0, 2, 1, 3).reshaped(B, L, -1)
        return wo(o)
    }
}

class LingMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    init(_ a: LingConfig, hiddenDims: Int? = nil) {
        let n = hiddenDims ?? a.intermediateSize
        _gate.wrappedValue = Linear(a.hiddenSize, n, bias: a.useBias)
        _down.wrappedValue = Linear(n, a.hiddenSize, bias: a.useBias)
        _up.wrappedValue = Linear(a.hiddenSize, n, bias: a.useBias)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { down(silu(gate(x)) * up(x)) }
}

/// mlx-lm bailing_moe.group_expert_select (sigmoid scores, expert bias only for the choice).
class LingGate: Module {
    let topK: Int, nGroup: Int, topkGroup: Int, numExperts: Int, scaling: Float, norm: Bool
    @ModuleInfo(key: "gate_proj") var proj: Linear
    @ModuleInfo(key: "expert_bias") var expertBias: MLXArray

    init(_ a: LingConfig) {
        topK = a.numExpertsPerToken; nGroup = a.nGroup; topkGroup = a.topkGroup; numExperts = a.numExperts
        scaling = a.routedScalingFactor; norm = a.normTopkProb
        _proj.wrappedValue = Linear(a.hiddenSize, a.numExperts, bias: false)
        _expertBias.wrappedValue = zeros([a.numExperts])
    }

    func select(_ x: MLXArray) -> (inds: MLXArray, scores: MLXArray) {
        let gates = proj(x)
        let orig = sigmoid(gates.asType(.float32))
        var s = orig + expertBias
        if nGroup > 1 {
            s = unflatten(s, axis: -1, shape: [nGroup, -1])
            let g = top(s, k: 2, axis: -1).sum(axis: -1, keepDims: true)
            let k = nGroup - topkGroup
            let gi = argPartition(g, kth: k - 1, axis: -2)[.ellipsis, ..<k, 0...]
            s = putAlong(s, stopGradient(gi), values: MLXArray(Float(0)), axis: -2)
            s = flattened(s, start: -2, end: -1)
        }
        let inds = stopGradient(argPartition(s, kth: numExperts - topK, axis: -1)[.ellipsis, (numExperts - topK)...])
        var w = takeAlong(orig, inds, axis: -1)
        if topK > 1 && norm { w = w / (w.sum(axis: -1, keepDims: true) + 1e-20) }
        w = w * scaling
        return (inds, w.asType(gates.dtype))
    }

    /// Prediction only (prefetch): the biased choice scores without group limiting.
    func choiceScores(_ x: MLXArray) -> MLXArray { sigmoid(proj(x).asType(.float32)) + expertBias }
}

class LingMoE: Module, UnaryLayer, MoEBlock {
    @ModuleInfo(key: "gate") var gate: LingGate
    @ModuleInfo(key: "shared_experts") var shared: LingMLP?
    var lid = 0
    weak var engine: ExpertEngine?

    init(_ a: LingConfig) {
        _gate.wrappedValue = LingGate(a)
        let sd = (a.moeSharedExpertIntermediateSize ?? a.moeIntermediateSize) * a.numSharedExperts
        _shared.wrappedValue = a.numSharedExperts > 0 ? LingMLP(a, hiddenDims: sd) : nil
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { engine!.moe(self, x) }
    func select(_ x: MLXArray) -> (inds: MLXArray, scores: MLXArray) { gate.select(x) }
    func choiceScores(_ x: MLXArray) -> MLXArray { gate.choiceScores(x) }
    func sharedOut(_ x: MLXArray) -> MLXArray? { shared.map { $0(x) } }
}

class LingBlock: Module {
    @ModuleInfo(key: "attention") var attention: LingAttention
    @ModuleInfo(key: "mlp") var mlp: Module & UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm

    init(_ a: LingConfig, layer: Int) {
        _attention.wrappedValue = LingAttention(a)
        _inNorm.wrappedValue = RMSNorm(dimensions: a.hiddenSize, eps: a.rmsNormEps)
        _postNorm.wrappedValue = RMSNorm(dimensions: a.hiddenSize, eps: a.rmsNormEps)
        _mlp.wrappedValue = (a.numExperts > 0 && layer >= a.firstKDenseReplace) ? LingMoE(a) : LingMLP(a)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?) -> MLXArray {
        let h = x + attention(inNorm(x), mask: mask, cache: cache)
        return h + mlp(postNorm(h))
    }
}

class LingInner: Module {
    let layers: [LingBlock]
    let norm: RMSNorm
    var embed: FlashEmbedding?

    init(_ a: LingConfig) {
        layers = (0 ..< a.hiddenLayers).map { LingBlock(a, layer: $0) }
        norm = RMSNorm(dimensions: a.hiddenSize, eps: a.rmsNormEps)
    }

    func callAsFunction(_ ids: MLXArray, cache: [KVCache]) -> MLXArray {
        var h = embed!(ids)
        let mask = createAttentionMask(h: h, cache: cache.first)
        for (i, l) in layers.enumerated() { h = l(h, mask: mask, cache: cache[i]) }
        return norm(h)
    }
}

class LingModel: Module, ChatLM {
    let model: LingInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear
    let config: LingConfig

    init(_ a: LingConfig) {
        config = a
        model = LingInner(a)
        _lmHead.wrappedValue = Linear(a.hiddenSize, a.vocabularySize, bias: false)
    }

    func callAsFunction(_ ids: MLXArray, cache: [KVCache]) -> MLXArray { lmHead(model(ids, cache: cache)) }

    var moeLayers: [LingMoE] { model.layers.compactMap { $0.mlp as? LingMoE } }
    var numLayers: Int { model.layers.count }
    var moeBlocks: [MoEBlock] { moeLayers }
    var moePostNorms: [MLXArray] { model.layers.filter { $0.mlp is LingMoE }.map { $0.postNorm.weight } }
    func setEmbedding(_ e: FlashEmbedding) { model.embed = e }
    var spec: EngineSpec {
        EngineSpec(numExperts: config.numExperts, topK: config.numExpertsPerToken, hidden: config.hiddenSize,
                   moeInter: config.moeIntermediateSize, groupSize: config.quantization.groupSize,
                   bits: config.quantization.bits, firstMoELayer: config.firstKDenseReplace)
    }
}

/// Quantized token embedding read from flash: exactly dequantize(weight[x], scales[x], biases[x]).
final class FlashEmbedding {
    struct Src { let fd: Int32; let base: Int64; let row: Int; let cols: Int; let dtype: DType }
    let w: Src, s: Src, b: Src, groupSize: Int, bits: Int

    init(file: URL, prefix: String, groupSize: Int, bits: Int) throws {
        let st = try Safetensors(file)
        let fd = open(file.path, O_RDONLY); _ = fcntl(fd, F_NOCACHE, 1)
        func src(_ c: String) -> Src {
            let t = st.tensors["\(prefix).\(c)"]!
            return Src(fd: fd, base: Int64(st.dataStart + t.begin), row: (t.end - t.begin) / t.shape[0],
                       cols: t.shape[1], dtype: t.dtype == "U32" ? .uint32 : .bfloat16)
        }
        w = src("weight"); s = src("scales"); b = src("biases")
        self.groupSize = groupSize; self.bits = bits
    }

    private func rows(_ src: Src, _ ids: [Int32]) -> MLXArray {
        var buf = [UInt8](repeating: 0, count: src.row * ids.count)
        buf.withUnsafeMutableBytes { p in
            for (i, t) in ids.enumerated() {
                _ = pread(src.fd, p.baseAddress! + i * src.row, src.row, src.base + Int64(t) * Int64(src.row))
            }
        }
        return MLXArray(Data(buf), [ids.count, src.cols], dtype: src.dtype)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let ids = x.flattened().asArray(Int32.self)
        let out = dequantized(rows(w, ids), scales: rows(s, ids), biases: rows(b, ids), groupSize: groupSize, bits: bits)
        return out.reshaped(x.shape + [out.dim(-1)])
    }
}

/// Minimal safetensors header reader.
struct Safetensors {
    struct T { let dtype: String; let shape: [Int]; let begin: Int; let end: Int }
    let tensors: [String: T]
    let dataStart: Int

    init(_ url: URL) throws {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        let n = h.readData(ofLength: 8).withUnsafeBytes { $0.load(as: UInt64.self) }
        let js = try JSONSerialization.jsonObject(with: h.readData(ofLength: Int(n))) as! [String: Any]
        var t: [String: T] = [:]
        for (k, v) in js where k != "__metadata__" {
            let d = v as! [String: Any]; let o = d["data_offsets"] as! [Int]
            t[k] = T(dtype: d["dtype"] as! String, shape: d["shape"] as! [Int], begin: o[0], end: o[1])
        }
        tensors = t; dataStart = 8 + Int(n)
    }
}
