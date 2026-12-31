package jp.axinc.ailia_kotlin

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.util.Log
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import androidx.camera.core.CameraInfo
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.view.isVisible
import axip.ailia.Ailia
import axip.ailia.AiliaModel
import java.util.concurrent.Executor
import kotlin.math.pow

/** Only the active session may publish camera frames. Native inference and release share one worker. */
internal class PadimCameraController(
    private val activity: MainActivity,
    private val worker: Executor,
    private val requestCamera: () -> Unit,
) {
    private val preview = activity.findViewById<ImageView>(R.id.padimPreview)
    private val status = activity.findViewById<TextView>(R.id.padimStatus)
    private val hint = activity.findViewById<TextView>(R.id.padimHint)
    private val progress = activity.findViewById<ProgressBar>(R.id.padimProgress)
    private val start = activity.findViewById<Button>(R.id.padimStart)
    private val stop = activity.findViewById<Button>(R.id.padimStop)
    private val camera = activity.findViewById<Spinner>(R.id.padimCamera)
    private val backbone = activity.findViewById<Spinner>(R.id.padimBackbone)
    private val backend = activity.findViewById<Spinner>(R.id.padimBackend)
    private val threshold = activity.findViewById<SeekBar>(R.id.padimThreshold)
    private val thresholdLabel = activity.findViewById<TextView>(R.id.padimThresholdLabel)
    private val environments = runCatching {
        Ailia.SetTemporaryCachePath(activity.cacheDir.absolutePath)
        AiliaModel.getEnvironments().filter(AiliaPadimSample::supports)
            .sortedByDescending { it.name.contains("OpenBlas", ignoreCase = true) }
    }.getOrElse { emptyList() }
    private var provider: ProcessCameraProvider? = null
    private var analysis: ImageAnalysis? = null
    @Volatile private var session: Session? = null
    @Volatile private var cutoff = 0f
    private var automatic = 0f

    init {
        backbone.adapter = adapter(PadimBackbone.values().map { it.displayName })
        backend.adapter = adapter(environments.map { it.name })
        stop.setOnClickListener { stop() }
        threshold.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(bar: SeekBar, value: Int, fromUser: Boolean) = adjustThreshold(value)
            override fun onStartTrackingTouch(bar: SeekBar) {}
            override fun onStopTrackingTouch(bar: SeekBar) {}
        })
        stop()
    }

    private fun adapter(names: List<String>) =
        ArrayAdapter(activity, android.R.layout.simple_spinner_item, names).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }

    private fun adjustThreshold(value: Int) {
        val scale = 2f.pow((value - 100) / 50f)
        cutoff = automatic * scale
        thresholdLabel.text = activity.getString(R.string.padim_threshold, cutoff, (100 * scale).toInt())
    }

    fun stop() {
        val old = session
        session = null
        camera.onItemSelectedListener = null
        analysis?.let {
            it.clearAnalyzer()
            provider?.unbind(it)
        }
        analysis = null
        if (old != null) worker.execute { old.sample.close() }
        preview.setImageDrawable(null)
        camera.isVisible = false
        threshold.isVisible = false
        thresholdLabel.isVisible = false
        backend.isEnabled = true
        backbone.isEnabled = true
        stop.isEnabled = false
        start.isEnabled = environments.isNotEmpty()
        start.setText(R.string.padim_start)
        progress.visibility = View.INVISIBLE
        hint.setText(R.string.padim_instructions)
        status.setTextColor(Color.WHITE)
        status.setText(if (environments.isEmpty()) R.string.padim_unavailable else R.string.padim_idle)
        start.setOnClickListener {
            if (ContextCompat.checkSelfPermission(activity, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                onPermission(true)
            } else {
                requestCamera()
            }
        }
    }

    fun onPermission(granted: Boolean) {
        if (!granted) {
            status.setText(R.string.padim_permission)
            return
        }
        if (session != null) return
        val active = Session(PadimBackbone.values()[backbone.selectedItemPosition])
        session = active
        val env = environments[backend.selectedItemPosition]
        backend.isEnabled = false
        backbone.isEnabled = false
        start.isEnabled = false
        stop.isEnabled = true
        status.setText(R.string.padim_loading)
        worker.execute {
            try {
                active.sample.open(env, active)
                active.ui { connect(active) }
            } catch (e: Exception) {
                active.fail(e)
            }
        }
    }

    private fun connect(active: Session) {
        val future = ProcessCameraProvider.getInstance(activity)
        future.addListener({
            if (session !== active) return@addListener
            try {
                val source = future.get()
                provider = source
                val cameras = source.availableCameraInfos.sortedBy { it.lensFacing != CameraSelector.LENS_FACING_BACK }
                check(cameras.isNotEmpty()) { activity.getString(R.string.padim_unavailable) }
                camera.adapter = adapter(cameras.map { info ->
                    activity.getString(when (info.lensFacing) {
                        CameraSelector.LENS_FACING_BACK -> R.string.padim_back
                        CameraSelector.LENS_FACING_FRONT -> R.string.padim_front
                        else -> R.string.padim_external
                    })
                })
                camera.isVisible = true
                camera.isEnabled = cameras.size > 1
                camera.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                    override fun onNothingSelected(parent: AdapterView<*>?) {}
                    override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                        if (session === active) bind(active, source, cameras[position])
                    }
                }
                start.setText(R.string.padim_record)
                start.setOnClickListener {
                    camera.isEnabled = false
                    start.isEnabled = false
                    threshold.isVisible = false
                    thresholdLabel.isVisible = false
                    status.setTextColor(Color.WHITE)
                    hint.setText(R.string.padim_instructions)
                    active.recordRequested = true
                }
            } catch (e: Exception) {
                active.fail(e)
            }
        }, ContextCompat.getMainExecutor(activity))
    }

    private fun bind(active: Session, source: ProcessCameraProvider, info: CameraInfo) {
        try {
            start.isEnabled = false
            analysis?.let {
                it.clearAnalyzer()
                source.unbind(it)
            }
            val stream = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
            analysis = stream
            val mirror = info.lensFacing == CameraSelector.LENS_FACING_FRONT
            var first = true
            stream.setAnalyzer(worker) { image ->
                if (session !== active) {
                    image.close()
                    return@setAnalyzer
                }
                try {
                    val time = image.imageInfo.timestamp
                    val frame = try { cameraCrop(image, mirror) } finally { image.close() }
                    if (first) {
                        first = false
                        active.ui {
                            if (analysis === stream) {
                                start.isEnabled = true
                                status.setText(R.string.padim_ready)
                            }
                        }
                    }
                    active.process(frame, time)
                } catch (e: Exception) {
                    active.fail(e)
                }
            }
            source.bindToLifecycle(activity, info.cameraSelector, stream)
        } catch (e: Exception) {
            active.fail(e)
        }
    }

    /** Equivalent field of view to resizing the shorter side to 256 and center-cropping to 224. */
    private fun cameraCrop(image: ImageProxy, mirror: Boolean): Bitmap {
        val source = image.toBitmap()
        val size = AiliaPadimSample.SIZE
        val scale = 256f / minOf(source.width, source.height)
        val matrix = Matrix().apply {
            postTranslate(-source.width / 2f, -source.height / 2f)
            postRotate(image.imageInfo.rotationDegrees.toFloat())
            postScale(if (mirror) -scale else scale, scale)
            postTranslate(size / 2f, size / 2f)
        }
        val frame = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(frame).drawBitmap(source, matrix, Paint(Paint.FILTER_BITMAP_FLAG))
        source.recycle()
        return frame
    }

    private inner class Session(model: PadimBackbone) : ModelDownloadListener {
        val sample = AiliaPadimSample(ModelDownloader.modelDirectory(activity), model)
        @Volatile var recordRequested = false
        private var capture: PadimCapture<Bitmap>? = null
        private var distribution: PadimDistribution? = null

        fun ui(action: () -> Unit) = activity.runOnUiThread { if (session === this) action() }

        fun fail(e: Exception) = ui {
            Log.e("PaDiM", "Session failed", e)
            stop()
            status.text = activity.getString(R.string.padim_error, e.message.orEmpty())
        }

        override fun onProgress(fileName: String, bytesDownloaded: Long, totalBytes: Long) {
            if (totalBytes > 0) ui {
                status.text = activity.getString(R.string.padim_download, (100 * bytesDownloaded / totalBytes).toInt())
            }
        }
        override fun onComplete() = Unit
        override fun onError(error: String) = Unit

        fun process(frame: Bitmap, timestamp: Long) {
            if (recordRequested) {
                recordRequested = false
                distribution = null
                capture = PadimCapture()
            }
            val recording = capture
            val model = distribution
            if (recording != null) {
                val complete = recording.offer(timestamp, frame)
                val count = recording.frames.size
                ui {
                    preview.setImageBitmap(frame)
                    progress.visibility = View.VISIBLE
                    progress.max = PadimCapture.COUNT
                    progress.progress = count
                    status.text = activity.getString(R.string.padim_recording, count)
                }
                if (complete) {
                    capture = null
                    train(recording.frames)
                }
            } else if (model != null) {
                val begin = System.nanoTime()
                val map = model.score(sample.features(frame))
                val peak = map.maxOrNull()!!
                val limit = cutoff
                val abnormal = peak > limit
                if (abnormal) AiliaPadimSample.overlay(frame, map, limit)
                val ms = (System.nanoTime() - begin) / 1_000_000
                ui {
                    preview.setImageBitmap(frame)
                    val label = activity.getString(if (abnormal) R.string.padim_anomaly else R.string.padim_normal)
                    status.setTextColor(if (abnormal) 0xffffb45c.toInt() else 0xffa6efc0.toInt())
                    status.text = activity.getString(R.string.padim_score, label, peak, ms)
                }
            } else {
                ui { preview.setImageBitmap(frame) }
            }
        }

        private fun train(frames: List<Bitmap>) {
            val refs = frames.mapIndexed { i, bitmap ->
                if (session !== this) return
                ui {
                    progress.progress = i
                    status.text = activity.getString(R.string.padim_training, i + 1)
                }
                sample.features(bitmap)
            }
            ui { status.setText(R.string.padim_fitting) }
            val model = PadimDistribution(refs)
            if (session !== this) return
            cutoff = model.threshold
            distribution = model
            ui {
                progress.visibility = View.INVISIBLE
                automatic = model.threshold
                threshold.progress = 100
                adjustThreshold(100)
                threshold.isVisible = true
                thresholdLabel.isVisible = true
                start.setText(R.string.padim_again)
                start.isEnabled = true
                hint.setText(R.string.padim_legend)
            }
        }
    }
}
