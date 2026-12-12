/*=============================================================================
  Written by   (contributor)
  ASR          CAM++'s weights out of an official 3D-Speaker checkpoint
               (ModelScope, Apache-2.0, pinned revision), on the device: the
               same tensors, names, order and bytes as the port's
               campplus-weights-convertor.py writes, so the result's SHA-256
               is the catalog's and the port's loader reads it unchanged.
               The checkpoint is a PyTorch zip (torch.save): data.pkl, a
               pickled dict of tensors, and one raw little-endian file per
               storage. The pickle is read by a small, closed interpreter: the
               opcodes torch.save writes for a state dict, and only four
               globals (the tensor rebuild, Float / Long storage, OrderedDict);
               anything else is refused, so no pickled code ever runs.
=============================================================================*/

package ai.vai.app.asr

import java.io.File
import java.util.zip.ZipFile

object CampplusPt {
    class Source(val repo: String, val file: String, val revision: String, val sha256: String)

    val ZH_EN = Source("iic/speech_campplus_sv_zh_en_16k-common_advanced", "campplus_cn_en_common.pt",
        "73001f7ab0bbf7a18739f6e0a48bc1bc74f7a271", "92f29b94e6948786a26778c9e302525d185bb08c8b9f5252ed98776902840199")
    val ZH_CN = Source("iic/speech_campplus_sv_zh-cn_16k-common", "campplus_cn_common.bin",
        "013c18884dffb82846cf472dd06dd4a08d97e2cd", "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8")

    private class Global(val name: String)
    private class Storage(val type: String, val key: String, val numel: Long)
    private class TensorRef(val storage: Storage, val offset: Long, val shape: List<Long>, val stride: List<Long>)
    private object Mark
    private object EmptyOrderedDict

    private val ALLOWED = setOf("torch._utils _rebuild_tensor_v2", "torch FloatStorage", "torch LongStorage",
        "collections OrderedDict")

    /** The state dict in data.pkl: names to tensors, in order. */
    private fun unpickle(b: ByteArray): LinkedHashMap<String, TensorRef> {
        val stack = ArrayList<Any?>()
        val memo = HashMap<Int, Any?>()
        var p = 0
        fun u8() = b[p++].toInt() and 0xFF
        fun le(n: Int): Long { var r = 0L; for (i in 0 until n) r = r or ((b[p + i].toLong() and 0xFF) shl (8 * i)); p += n; return r }
        fun line(): String { val s = p; while (b[p] != '\n'.code.toByte()) p++; return b.decodeToString(s, p++) }
        fun popMark(): List<Any?> {
            val at = stack.indexOfLast { it === Mark }
            require(at >= 0) { "pickle: no mark" }
            val items = stack.subList(at + 1, stack.size).toList()
            while (stack.size > at) stack.removeAt(stack.size - 1)
            return items
        }
        fun pop() = stack.removeAt(stack.size - 1)
        fun push(v: Any?) { stack.add(v) }
        fun ints(v: Any?) = (v as List<*>).map { (it as Number).toLong() }
        while (true) {
            when (val op = u8()) {
                0x80 -> u8()                                         // PROTO
                '}'.code -> push(LinkedHashMap<Any?, Any?>())     // EMPTY_DICT
                ')'.code -> push(emptyList<Any?>())               // EMPTY_TUPLE
                '('.code -> push(Mark)                            // MARK
                'q'.code -> memo[u8()] = stack.last()                // BINPUT
                'r'.code -> memo[le(4).toInt()] = stack.last()       // LONG_BINPUT
                'h'.code -> push(memo.getValue(u8()))             // BINGET
                'j'.code -> push(memo.getValue(le(4).toInt()))    // LONG_BINGET
                'X'.code -> { val n = le(4).toInt(); push(b.decodeToString(p, p + n)); p += n }   // BINUNICODE
                'K'.code -> push(u8().toLong())                   // BININT1
                'M'.code -> push(le(2))                           // BININT2
                'J'.code -> push(le(4).toInt().toLong())          // BININT (signed)
                0x89 -> push(false)                               // NEWFALSE
                0x88 -> push(true)                                // NEWTRUE
                'N'.code -> push(null)                            // NONE
                't'.code -> push(popMark())                       // TUPLE
                0x85 -> push(listOf(pop()))                       // TUPLE1
                0x86 -> { val y = pop(); val x = pop(); push(listOf(x, y)) }                  // TUPLE2
                0x87 -> { val z = pop(); val y = pop(); val x = pop(); push(listOf(x, y, z)) } // TUPLE3
                'c'.code -> {                                        // GLOBAL
                    val name = line() + " " + line()
                    require(name in ALLOWED) { "pickle: global $name is not a state dict's" }
                    push(Global(name))
                }
                'Q'.code -> {                                        // BINPERSID: ('storage', type, key, location, numel)
                    val t = pop() as List<*>
                    require(t.size == 5 && t[0] == "storage") { "pickle: unknown persistent id" }
                    push(Storage((t[1] as Global).name, t[2] as String, (t[4] as Number).toLong()))
                }
                'R'.code -> {                                        // REDUCE
                    val args = pop() as List<*>
                    val f = pop() as Global
                    push(when (f.name) {
                        "collections OrderedDict" -> { require(args.isEmpty()); EmptyOrderedDict }
                        "torch._utils _rebuild_tensor_v2" ->
                            TensorRef(args[0] as Storage, (args[1] as Number).toLong(), ints(args[2]), ints(args[3]))
                        else -> error("pickle: cannot call ${f.name}")
                    })
                }
                'u'.code -> {                                        // SETITEMS
                    val items = popMark()
                    @Suppress("UNCHECKED_CAST") val d = stack.last() as LinkedHashMap<Any?, Any?>
                    for (i in items.indices step 2) d[items[i]] = items[i + 1]
                }
                's'.code -> {                                        // SETITEM
                    val v = pop(); val k = pop()
                    @Suppress("UNCHECKED_CAST") (stack.last() as LinkedHashMap<Any?, Any?>)[k] = v
                }
                '.'.code -> {                                        // STOP
                    val d = stack.single() as Map<*, *>
                    return LinkedHashMap<String, TensorRef>().apply { for ((k, v) in d) put(k as String, v as TensorRef) }
                }
                else -> error("pickle: opcode 0x${op.toString(16)} at ${p - 1} is not a state dict's")
            }
        }
    }

    /** The safetensors file campplus-weights-convertor.py writes, byte for byte. */
    fun toSafetensors(checkpoint: File, source: Source): ByteArray = ZipFile(checkpoint).use { zip ->
        val pkl = zip.entries().asSequence().firstOrNull { it.name.endsWith("/data.pkl") }
            ?: error("${checkpoint.name}: not a PyTorch checkpoint (no data.pkl)")
        val prefix = pkl.name.removeSuffix("data.pkl")
        val state = unpickle(zip.getInputStream(pkl).use { it.readBytes() })
        val tensors = LinkedHashMap<String, Pair<List<Long>, ByteArray>>()
        val storages = HashMap<String, ByteArray>()
        for ((name, t) in state) {
            if (name.endsWith("num_batches_tracked")) continue
            require(t.storage.type == "torch FloatStorage") { "$name is ${t.storage.type}, not float32" }
            var expect = 1L
            for (i in t.shape.indices.reversed()) {
                require(t.shape[i] == 1L || t.stride[i] == expect) { "$name is not contiguous" }
                expect *= t.shape[i]
            }
            val data = storages.getOrPut(t.storage.key) {
                val e = zip.getEntry(prefix + "data/" + t.storage.key) ?: error("$name: storage ${t.storage.key} missing")
                zip.getInputStream(e).use { it.readBytes() }.also {
                    require(it.size.toLong() == t.storage.numel * 4) { "$name: storage ${t.storage.key} truncated" }
                }
            }
            val from = (t.offset * 4).toInt()
            require(from + expect * 4 <= data.size) { "$name: past its storage" }
            tensors[name] = t.shape to data.copyOfRange(from, from + (expect * 4).toInt())
        }

        val sb = StringBuilder()
        sb.append("{\"__metadata__\":{\"source\":\"").append(source.repo).append(' ').append(source.file)
            .append("\",\"revision\":\"").append(source.revision).append("\",\"sha256\":\"").append(source.sha256)
            .append("\",\"license\":\"Apache-2.0\"}")
        var offset = 0L
        for ((name, v) in tensors) {
            sb.append(",\"").append(name).append("\":{\"dtype\":\"F32\",\"shape\":[").append(v.first.joinToString(","))
                .append("],\"data_offsets\":[").append(offset).append(",").append(offset + v.second.size).append("]}")
            offset += v.second.size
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
        for ((_, v) in tensors) { v.second.copyInto(out, p); p += v.second.size }
        out
    }
}
