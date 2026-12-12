/*=============================================================================
  Written by   (contributor)
  Models       The checkpoints the app offers, pinned to one Hugging Face
               commit each, every file with its size and SHA-256
               (tools/pin_models.py prints these). Picked per tab as the
               smallest well-supported checkpoint of a model upstream vAi
               already ports that fits a 12 GB phone in FP16:

                 LLM     Gemma 3 1B-it        models/production/gemma3   (default)
                         Llama 3.2 1B-Instruct models/production/llama3
                 VLM     SmolVLM2 500M        models/experimental/smolvlm2 (default)
                         SmolVLM2 256M        models/experimental/smolvlm2
                         Qwen3-VL 2B-Instruct models/experimental/qwen3vl
                         LFM2.5-VL 450M       models/experimental/lfm2vl
                 Vision  SAM 3.1              models/experimental/sam3, installed by
                                              the port's prepare-assets.py conversion
                                              (or an import of a folder it made)
                 Face    SimSwap 224 + SCRFD-10G models/experimental/faceswap, installed
                                              by the port's convert-checkpoint.py
                                              (an import of the folder it wrote)
                 ASR     Qwen3-ASR 0.6B       models/experimental/qwen3asr (port in progress)
                         Silero VAD           models/experimental/silerovad (port in progress)

               The Gemma and Llama originals are gated (google/..., meta-llama/...);
               the app downloads unsloth's public mirrors, whose weight files are
               byte-identical (same LFS SHA-256) and whose licence terms are the
               same. Weights are never bundled or committed.
=============================================================================*/

package ai.vai.app.model

/** The Models tab's categories, in its order. */
enum class Task { VISION, FACE, VLM, VLA, LLM, ASR }

/** [url]: where it comes from when not the spec's Hugging Face repo (a pinned GitHub raw URL). */
data class ModelFile(val name: String, val size: Long, val sha256: String, val url: String? = null)

data class Licence(
    val name: String,
    val url: String,
    /** Whether the team's rules accept it (hints: Gemma / Llama terms ok, no non-commercial). */
    val acceptedByTeam: Boolean,
    val note: String = "",
)

data class ModelSpec(
    val id: String,              // the engine kind the native side knows (text_engines.h)
    val task: Task,
    val displayName: String,
    val repo: String,            // where the app downloads from
    val revision: String,
    val files: List<ModelFile>,
    val licence: Licence,
    /** The original repo when it is gated (the mirror is what the app uses), else null. */
    val gatedOriginal: String? = null,
    val vaiSource: String,       // models/<impl>/<model> in vAi
    val params: Long,            // parameters (weights the GPU holds)
    val kvBytesPerToken: Long,   // FP16 KV cache per context token (attention layers only)
    val defaultContext: Int,
    val supportsFp32: Boolean = true,
    val acceptsImages: Boolean = false,
    val maxImagesPerTurn: Int = 0,
    /** Installed by a prepare step (conversion) instead of a file download; shown on the card. */
    val installStep: String? = null,
    /** Not downloadable / runnable yet; why (shown on the card). */
    val pendingReason: String? = null,
    /**
     * The file the app makes from the downloaded [files] on the device (a weight conversion),
     * checked by its own SHA-256; the downloads are removed once it is made.
     */
    val converted: ModelFile? = null,
    /** The downloads stay next to [converted] (the engine reads both), else they go once it is made. */
    val keepSources: Boolean = false,
) {
    val downloadBytes: Long get() = files.sumOf { it.size }
    /** Downloadable files, or a prepare step that makes them on this machine. */
    val installable: Boolean get() = files.isNotEmpty() || installStep != null
    fun url(file: ModelFile) = file.url ?: "https://huggingface.co/$repo/resolve/$revision/${file.name}"
    val pageUrl get() = if (files.any { it.url?.startsWith("https://raw.githubusercontent.com/") == true })
        "https://github.com/$repo/tree/$revision" else "https://huggingface.co/$repo/tree/$revision"
}

object ModelCatalog {
    private val gemmaLicence = Licence("Gemma Terms of Use", "https://ai.google.dev/gemma/terms", true,
        "Use restrictions apply (Gemma Prohibited Use Policy); weights are fetched, never redistributed.")
    private val llamaLicence = Licence("Llama 3.2 Community License", "https://www.llama.com/llama3_2/license/", true,
        "Attribution (\"Built with Llama\") and the Acceptable Use Policy apply; 700M MAU clause.")

    val gemma3_1b = ModelSpec(
        id = "gemma3-1b", task = Task.LLM, displayName = "Gemma 3 1B-it",
        repo = "unsloth/gemma-3-1b-it", revision = "5b11413a10db4e486ef16a20101fd028f8f2499c",
        files = listOf(
            ModelFile("model.safetensors", 1999811208L, "3d4ef8d71c14db7e448a09ebe891cfb6bf32c57a9b44499ae0d1c098e48516b6"),
            ModelFile("tokenizer.json", 33384568L, "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795"),
            ModelFile("config.json", 902L, "c5b2136c452797c0c52cba5793ced59d95453dfdc3444433b03e27699ff1c2cd"),
        ),
        licence = gemmaLicence, gatedOriginal = "google/gemma-3-1b-it",
        vaiSource = "models/production/gemma3", params = 999_885_952L,
        kvBytesPerToken = 26L * 1 * 256 * 2 * 2, defaultContext = 4096,
    )

    val llama3_1b = ModelSpec(
        id = "llama3-1b", task = Task.LLM, displayName = "Llama 3.2 1B-Instruct",
        repo = "unsloth/Llama-3.2-1B-Instruct", revision = "5a8abab4a5d6f164389b1079fb721cfab8d7126c",
        files = listOf(
            ModelFile("model.safetensors", 2471645608L, "1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f"),
            ModelFile("tokenizer.json", 17209920L, "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"),
            ModelFile("config.json", 894L, "dfb67fd8afe73a1c75245824ef9d64a6ba8983025447e3bf76aa1ea57ee46152"),
        ),
        licence = llamaLicence, gatedOriginal = "meta-llama/Llama-3.2-1B-Instruct",
        vaiSource = "models/production/llama3", params = 1_235_814_400L,
        kvBytesPerToken = 16L * 8 * 64 * 2 * 2, defaultContext = 4096,
    )

    val qwen3vl_2b = ModelSpec(
        id = "qwen3vl-2b", task = Task.VLM, displayName = "Qwen3-VL 2B-Instruct",
        repo = "Qwen/Qwen3-VL-2B-Instruct", revision = "89644892e4d85e24eaac8bacfd4f463576704203",
        files = listOf(
            ModelFile("model.safetensors", 4255140312L, "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"),
            ModelFile("tokenizer.json", 7032403L, "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"),
            ModelFile("config.json", 1505L, "bec4b3d446efa05807365c9e1cec03ac590836879d02f3a6da879971154bdd3b"),
        ),
        licence = Licence("Apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0", true),
        vaiSource = "models/experimental/qwen3vl", params = 2_127_532_032L,
        // Every image is 576 tokens (768 x 768): four take 2304 of the 4096.
        kvBytesPerToken = 28L * 8 * 128 * 2 * 2, defaultContext = 4096,
        acceptsImages = true, maxImagesPerTurn = 4,
    )

    val lfm2vl_450m = ModelSpec(
        id = "lfm2vl-450m", task = Task.VLM, displayName = "LFM2.5-VL 450M",
        repo = "LiquidAI/LFM2.5-VL-450M", revision = "fc6221ca597f3315e4f82fc2df606783267b34ba",
        files = listOf(
            ModelFile("model.safetensors", 897484568L, "2f6deb5dd43707de5cfe3c59470d3bccf4c3112a810a74570499f4728d412eea"),
            ModelFile("tokenizer.json", 4733040L, "f3910942aa907c48b0cc20ec426ee38bfa8dcda8feecf035ced981918cb30f14"),
            ModelFile("config.json", 2373L, "ab0de32d57b83b8b0cbb4526e096cf1e8adc1d8b6a09cb55df38597866eae53f"),
        ),
        licence = Licence("LFM Open License v1.0", "https://huggingface.co/LiquidAI/LFM2.5-VL-450M/blob/main/LICENSE",
            true, "Free below USD 10M annual revenue; above that a commercial licence is needed. Check before EVA use."),
        vaiSource = "models/experimental/lfm2vl", params = 448_000_000L,
        // One image is tiled (up to ~2800 tokens); several go in whole, at most 256 tokens each.
        kvBytesPerToken = 6L * 8 * 64 * 2 * 2, defaultContext = 4096,
        acceptsImages = true, maxImagesPerTurn = 4,
    )

    private val apache = Licence("Apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0", true)

    /** SmolVLM2: the official FP32 checkpoints; FP16 is a cast at load time. 64 tokens per image. */
    val smolvlm2_500m = ModelSpec(
        id = "smolvlm2-500m", task = Task.VLM, displayName = "SmolVLM2 500M",
        repo = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", revision = "4cde9d208e19519c36917aa170fffc7e381aa0ad",
        files = listOf(
            ModelFile("model.safetensors", 2029990624L, "b9bfd456c9472c0acd5719d6e514c4b859891af205ee1a736552fd3497b8b0c3"),
            ModelFile("tokenizer.json", 3548256L, "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a"),
            ModelFile("config.json", 3767L, "ea6bc1237e96247f6258de3e202e2e62b93d6f386dc47e7b36b5588bf3a15e17"),
        ),
        licence = apache,
        vaiSource = "models/experimental/smolvlm2", params = 507_482_304L,
        kvBytesPerToken = 32L * 5 * 64 * 2 * 2, defaultContext = 4096,
        acceptsImages = true, maxImagesPerTurn = 6,
    )

    val smolvlm2_256m = ModelSpec(
        id = "smolvlm2-256m", task = Task.VLM, displayName = "SmolVLM2 256M",
        repo = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct", revision = "9cda5c165b28c68a52e9bb542d2b89f0f6963709",
        files = listOf(
            ModelFile("model.safetensors", 1025998224L, "dcc8f4c00d30d70bb3028a1bfc373e1b1972e25919f8788183cae4ae72431ce2"),
            ModelFile("tokenizer.json", 3548256L, "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a"),
            ModelFile("config.json", 3812L, "756cb7d37d7659c9d5a71c563f9d2530f9dd674ab7e909d8d0dd5b1a2d3e8317"),
        ),
        licence = apache,
        vaiSource = "models/experimental/smolvlm2", params = 256_484_928L,
        kvBytesPerToken = 30L * 3 * 64 * 2 * 2, defaultContext = 4096,
        acceptsImages = true, maxImagesPerTurn = 6,
    )

    /**
     * SAM 3.1: the same config, processor and tokenizer as SAM 3 (image I/O unchanged). The
     * official checkpoint is sam3.1_multiplex.pt (PyTorch, ~3.5 GB, gated); the SAM port's
     * prepare-assets.py turns it into a vAi-loadable safetensors on this machine, so the app
     * installs it through that prepare step, not a raw file download.
     */
    val sam3 = ModelSpec(
        id = "sam3", task = Task.VISION, displayName = "SAM 3.1",
        repo = "facebook/sam3.1", revision = "daa63191845a41281374e725f4c9e51c7a824460", files = emptyList(),
        licence = Licence("SAM License (Meta, 2025-11-19), gated", "https://huggingface.co/facebook/sam3.1", true,
            "Custom licence (not OSI); outputs carry its notice. Converted weights must not be re-uploaded."),
        gatedOriginal = "facebook/sam3.1",
        vaiSource = "models/experimental/sam3", params = 840_000_000L,
        kvBytesPerToken = 0, defaultContext = 0, acceptsImages = true,
        installStep = "models/experimental/sam3/prepare-assets.py (sam3.1_multiplex.pt -> safetensors, on this machine)",
    )

    /**
     * Speech to text: Qwen3-ASR 0.6B (audio encoder + Qwen3 decoder, BF16 upstream, FP16 at load).
     * KV: 28 decoder layers x 8 KV heads x 128 x (K, V) x 2 bytes. A 12 s segment is ~160 audio
     * tokens plus the text, so 1024 tokens of context is plenty.
     */
    val qwen3asr_06b = ModelSpec(
        id = "qwen3asr-0.6b", task = Task.ASR, displayName = "Qwen3-ASR 0.6B",
        repo = "Qwen/Qwen3-ASR-0.6B", revision = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
        files = listOf(
            ModelFile("model.safetensors", 1876091704L, "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea"),
            ModelFile("tokenizer_config.json", 12487L, "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c"),
            ModelFile("vocab.json", 2776833L, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
            ModelFile("merges.txt", 1671853L, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
        ),
        // The engine reads model.safetensors and the tokenizer; its config is the port's ModelConfig.
        converted = ModelFile("tokenizer.json", 5367527L, "bebd6d45b56a3e743ed42dbf5a38fc4d7c56f69dfd366e62e46ad0a3fba0ea4c"), keepSources = true,
        licence = Licence("Apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0", true),
        vaiSource = "models/experimental/qwen3asr", params = 938_008_576L,
        kvBytesPerToken = 28L * 8 * 128 * 2 * 2, defaultContext = 1024,
    )

    /**
     * Silero VAD: the official silero_vad.onnx (MIT) from GitHub at the pinned revision,
     * SHA-256 checked, then its 16 kHz weights copied into model.safetensors on the device
     * (SileroOnnx, the twin of the port's silero-weights-convertor.py: the same bytes, checked
     * by the converter output's SHA-256). No ONNX runtime; the ONNX is deleted afterwards.
     */
    val sileroVad = ModelSpec(
        id = "silero-vad", task = Task.ASR, displayName = "Silero VAD",
        repo = "snakers4/silero-vad", revision = "1e261b036686cd0017d500ee96acd1c4ba572a9d",
        files = listOf(
            ModelFile("silero_vad.onnx", 2327524L, "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
                url = "https://raw.githubusercontent.com/snakers4/silero-vad/1e261b036686cd0017d500ee96acd1c4ba572a9d/src/silero_vad/data/silero_vad.onnx"),
        ),
        converted = ModelFile("model.safetensors", 1240124L, "6463078b70391015c1baee9afefac174f8da5d365fdb514f64e0caf50e9434d3"),
        licence = Licence("MIT", "https://github.com/snakers4/silero-vad/blob/1e261b036686cd0017d500ee96acd1c4ba572a9d/LICENSE", true),
        vaiSource = "models/experimental/silerovad", params = 309_633L, kvBytesPerToken = 0, defaultContext = 0,
    )

    /**
     * Face swap: SimSwap 224 (generator 55.05M + netArc 52.24M, CC BY-NC 4.0) and insightface's
     * SCRFD-10G (4.23M, non-commercial research only). Not for the team's product (non-commercial):
     * an internal demo. The port's convert-checkpoint.py turns the official checkpoints into three
     * safetensors, bit for bit; the app imports that folder (FaceSwapPreparer pins their SHA-256).
     */
    val faceswap = ModelSpec(
        id = "faceswap", task = Task.FACE, displayName = "SimSwap 224 · SCRFD-10G",
        repo = "neuralchen/SimSwap", revision = "1.0", files = emptyList(),
        licence = Licence("CC BY-NC 4.0 (SimSwap) · insightface models: non-commercial research only",
            "https://github.com/neuralchen/SimSwap/blob/main/LICENSE", false,
            "Non-commercial: an internal demo only, never in a product or on Play. Use photos of people who agreed."),
        vaiSource = "models/experimental/faceswap", params = 111_520_000L,
        kvBytesPerToken = 0, defaultContext = 0, supportsFp32 = true, acceptsImages = true,
        installStep = "models/experimental/faceswap/convert-checkpoint.py (official checkpoints -> safetensors, on a computer)",
    )

    val all = listOf(gemma3_1b, llama3_1b, smolvlm2_500m, smolvlm2_256m, qwen3vl_2b, lfm2vl_450m, sam3, faceswap, qwen3asr_06b, sileroVad)

    /**
     * VLA: listed so the category is there, not offered. No VLA inference in this app yet
     * (examples/android-vla runs them); nothing to download, no numbers claimed.
     */
    private val vlaPending = "Coming to this app: VLA inference is not in vai-app yet (examples/android-vla runs VLAs)."
    private val vlaLicence = Licence("To be checked", "", false, "Its licence is checked before it is offered here.")
    private fun upcoming(id: String, name: String, source: String) = ModelSpec(
        id = id, task = Task.VLA, displayName = name, repo = "", revision = "", files = emptyList(),
        licence = vlaLicence, vaiSource = source, params = 0, kvBytesPerToken = 0, defaultContext = 0,
        pendingReason = vlaPending,
    )
    val upcomingVla = listOf(
        upcoming("vla-adapter", "VLA-Adapter", "models/experimental/vla_adapter (vAi Android branch)"),
        upcoming("evo1", "Evo-1", "not ported to vAi yet"),
        upcoming("vla-jepa", "VLA-JEPA", "not ported to vAi yet"),
    )

    /** What the Models tab lists: the installable models, then the VLAs to come. */
    val listed = all + upcomingVla

    fun forTask(task: Task) = listed.filter { it.task == task }
    fun byId(id: String) = listed.firstOrNull { it.id == id }
}

/** GPU memory a model needs, by the numbers the catalog holds (weights + KV cache + headroom). */
object MemoryBudget {
    /** Activations, staging and the driver's own: a flat allowance on top (measured peaks stay below). */
    const val ACTIVATION_ALLOWANCE = 512L shl 20

    fun weights(spec: ModelSpec, fp16: Boolean) = spec.params * (if (fp16) 2 else 4)

    fun kvCache(spec: ModelSpec, context: Int) = spec.kvBytesPerToken * context

    fun total(spec: ModelSpec, fp16: Boolean, context: Int = spec.defaultContext) =
        weights(spec, fp16) + kvCache(spec, context) + ACTIVATION_ALLOWANCE

    /**
     * Whether it fits a 12 GB phone's safe GPU budget. FP32 results were seen to go wrong on
     * a phone GPU above about 4.5 GB of GPU memory, so that is the line, not the 12 GB.
     */
    const val PHONE_SAFE_BYTES = 4_500L * 1024 * 1024

    fun fitsPhone(spec: ModelSpec, fp16: Boolean = true, context: Int = spec.defaultContext) =
        total(spec, fp16, context) <= PHONE_SAFE_BYTES
}
