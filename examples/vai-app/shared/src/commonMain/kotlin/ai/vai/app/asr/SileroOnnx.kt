/*=============================================================================
  Written by   (contributor)
  ASR          Silero VAD's weights out of the official silero_vad.onnx
               (snakers4/silero-vad, MIT, pinned revision), on the device:
               the same tensors, names, order and bytes as the port's
               silero-weights-convertor.py writes, so the result's SHA-256 is
               the catalog's and the port's loader reads it unchanged. The
               ONNX is protobuf; only the few fields on the path to the 16 kHz
               branch's Constant nodes are read (no ONNX runtime, no protobuf
               library): ModelProto.graph -> the If on sr == 16000 ->
               then_branch -> Constant nodes -> TensorProto (dims, raw_data or
               float_data).
=============================================================================*/

package ai.vai.app.asr

object SileroOnnx {
    const val PREFIX = "If_0_then_branch__Inline_0__"
    const val ONNX_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
    const val REVISION = "1e261b036686cd0017d500ee96acd1c4ba572a9d"

    val SHAPES: Map<String, List<Long>> = linkedMapOf(
        "stft.forward_basis_buffer" to listOf(258L, 1, 256),
        "encoder.0.reparam_conv.weight" to listOf(128L, 129, 3),
        "encoder.0.reparam_conv.bias" to listOf(128L),
        "encoder.1.reparam_conv.weight" to listOf(64L, 128, 3),
        "encoder.1.reparam_conv.bias" to listOf(64L),
        "encoder.2.reparam_conv.weight" to listOf(64L, 64, 3),
        "encoder.2.reparam_conv.bias" to listOf(64L),
        "encoder.3.reparam_conv.weight" to listOf(128L, 64, 3),
        "encoder.3.reparam_conv.bias" to listOf(128L),
        "decoder.rnn.weight_ih" to listOf(512L, 128),
        "decoder.rnn.weight_hh" to listOf(512L, 128),
        "decoder.rnn.bias_ih" to listOf(512L),
        "decoder.rnn.bias_hh" to listOf(512L),
        "decoder.decoder.2.weight" to listOf(1L, 128, 1),
        "decoder.decoder.2.bias" to listOf(1L),
    )

    class Tensor(val dims: List<Long>, val dataType: Int, val littleEndianFloats: ByteArray?, val int64: List<Long>)

    /** A protobuf message: its fields in order (number, wire type, value: Long or a byte range). */
    private class Msg(private val b: ByteArray, private val from: Int, private val to: Int) {
        class Field(val num: Int, val wire: Int, val varint: Long, val start: Int, val end: Int)

        fun fields(): List<Field> {
            val out = ArrayList<Field>()
            var p = from
            fun varint(): Long {
                var r = 0L; var shift = 0
                while (true) {
                    val x = b[p++].toInt() and 0xFF
                    r = r or ((x and 0x7F).toLong() shl shift)
                    if (x < 0x80) return r
                    shift += 7
                    require(shift < 64) { "bad varint" }
                }
            }
            while (p < to) {
                val key = varint()
                val num = (key ushr 3).toInt(); val wire = (key and 7).toInt()
                when (wire) {
                    0 -> out += Field(num, 0, varint(), 0, 0)
                    1 -> { out += Field(num, 1, 0, p, p + 8); p += 8 }
                    2 -> { val n = varint().toInt(); require(n >= 0 && p + n <= to) { "bad length" }; out += Field(num, 2, 0, p, p + n); p += n }
                    5 -> { out += Field(num, 5, 0, p, p + 4); p += 4 }
                    else -> error("unsupported wire type $wire")
                }
            }
            require(p == to) { "truncated message" }
            return out
        }

        fun sub(f: Field) = Msg(b, f.start, f.end)
        fun bytes(f: Field) = b.copyOfRange(f.start, f.end)
        fun string(f: Field) = bytes(f).decodeToString()
        /** A repeated int64: packed (wire 2) or one per field (wire 0). */
        fun int64s(fs: List<Field>): List<Long> = fs.flatMap { f ->
            if (f.wire == 0) listOf(f.varint) else Msg(b, f.start, f.end).packedVarints()
        }
        fun packedVarints(): List<Long> {
            val out = ArrayList<Long>(); var p = from
            while (p < to) {
                var r = 0L; var shift = 0
                while (true) { val x = b[p++].toInt() and 0xFF; r = r or ((x and 0x7F).toLong() shl shift); if (x < 0x80) break; shift += 7 }
                out += r
            }
            return out
        }
    }

    private fun Msg.all(num: Int) = fields().filter { it.num == num }
    private fun Msg.one(num: Int) = fields().firstOrNull { it.num == num }

    private fun tensor(m: Msg): Tensor {
        val f = m.fields()
        val dims = m.int64s(f.filter { it.num == 1 })
        val type = f.firstOrNull { it.num == 2 }?.varint?.toInt() ?: 0
        val raw = f.firstOrNull { it.num == 9 }?.let { m.bytes(it) }
        // float_data (4): packed floats, or one fixed32 per field
        val floats = f.filter { it.num == 4 }.takeIf { it.isNotEmpty() }?.let { fs -> fs.map { m.bytes(it) }.reduce { a, c -> a + c } }
        val int64 = m.int64s(f.filter { it.num == 7 })
        return Tensor(dims, type, raw ?: floats, int64)
    }

    /** NodeProto: (op_type, outputs, attributes by name). */
    private class Node(val op: String, val outputs: List<String>, val attrs: Map<String, Pair<Msg, Msg.Field>>)

    private fun node(m: Msg): Node {
        val f = m.fields()
        val attrs = f.filter { it.num == 5 }.associate { a ->
            val am = m.sub(a)
            (am.one(1)?.let { am.string(it) } ?: "") to (am to a)
        }
        return Node(f.firstOrNull { it.num == 4 }?.let { m.string(it) } ?: "", f.filter { it.num == 2 }.map { m.string(it) }, attrs)
    }

    private fun graphNodes(g: Msg) = g.all(1).map { node(g.sub(it)) to g.sub(it) }

    /** Name -> little-endian FP32 bytes, in the 16 kHz branch's order. */
    fun extract(onnx: ByteArray): LinkedHashMap<String, Pair<List<Long>, ByteArray>> {
        val model = Msg(onnx, 0, onnx.size)
        val graph = model.sub(model.one(7) ?: error("no graph in the ONNX file"))
        val head = graphNodes(graph).map { it.first }
        require(head.size >= 3 && head[0].op == "Constant" && head[1].op == "Equal" && head[2].op == "If") {
            "unexpected graph: no If on the sample rate"
        }
        val sr = attrTensor(head[0], "value")
        require(sr.int64.firstOrNull() == 16000L || (sr.littleEndianFloats?.let { le64(it) } == 16000L)) {
            "unexpected graph: the If does not test sr == 16000"
        }
        val (am, _) = head[2].attrs["then_branch"] ?: error("If without then_branch")
        val g = am.sub(am.one(6) ?: error("then_branch is not a graph"))
        val out = LinkedHashMap<String, Pair<List<Long>, ByteArray>>()
        for ((n, _) in graphNodes(g)) {
            if (n.op != "Constant") continue
            val o = n.outputs.firstOrNull() ?: continue
            if (!o.startsWith(PREFIX)) continue
            val name = o.removePrefix(PREFIX)
            val shape = SHAPES[name] ?: continue
            val t = attrTensor(n, "value")
            require(t.dataType == 1) { "$name: data type ${t.dataType}, expected FP32 (1)" }
            require(t.dims == shape) { "$name: shape ${t.dims}, expected $shape" }
            val bytes = t.littleEndianFloats ?: error("$name: no data")
            require(bytes.size.toLong() == shape.fold(4L) { a, d -> a * d }) { "$name: ${bytes.size} bytes" }
            out[name] = shape to bytes
        }
        val missing = SHAPES.keys - out.keys
        require(missing.isEmpty()) { "not in the 16 kHz branch: ${missing.sorted()}" }
        return out
    }

    private fun le64(b: ByteArray): Long = (0 until minOf(8, b.size)).fold(0L) { a, i -> a or ((b[i].toLong() and 0xFF) shl (8 * i)) }

    private fun attrTensor(n: Node, name: String): Tensor {
        val (am, _) = n.attrs[name] ?: error("${n.op} without $name")
        return tensor(am.sub(am.one(5) ?: error("$name is not a tensor")))
    }

    /** The safetensors file silero-weights-convertor.py writes, byte for byte. */
    fun toSafetensors(onnx: ByteArray): ByteArray {
        val w = extract(onnx)
        val sb = StringBuilder()
        sb.append("{\"__metadata__\":{\"source\":\"snakers4/silero-vad silero_vad.onnx\",\"revision\":\"").append(REVISION)
            .append("\",\"sha256\":\"").append(ONNX_SHA256).append("\",\"license\":\"MIT\"}")
        var offset = 0L
        for ((name, v) in w) {
            val (shape, bytes) = v
            sb.append(",\"").append(name).append("\":{\"dtype\":\"F32\",\"shape\":[").append(shape.joinToString(","))
                .append("],\"data_offsets\":[").append(offset).append(",").append(offset + bytes.size).append("]}")
            offset += bytes.size
        }
        sb.append("}")
        var header = sb.toString().encodeToByteArray()
        val pad = (8 - header.size % 8) % 8
        if (pad > 0) header += ByteArray(pad) { ' '.code.toByte() }
        val out = ByteArray(8 + header.size + offset.toInt())
        val len = header.size.toLong()
        for (i in 0 until 8) out[i] = (len ushr (8 * i)).toByte()
        header.copyInto(out, 8)
        var p = 8 + header.size
        for ((_, v) in w) { v.second.copyInto(out, p); p += v.second.size }
        return out
    }
}
